"""Train and evaluate relation-group LoRA experts on ULTRA with CMA-ES."""

import argparse
import copy
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from easydict import EasyDict
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch_geometric.data import Data


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parents[1] / "data"
DEFAULT_CHECKPOINT = ROOT / "ckpts" / "ultra_4g.pth"
FALLBACK_DIR = Path("output") / "lora_grouped_layernorm_log_discount_cma"
INGRAM_FAMILIES = {"FBIngram": "fb", "NLIngram": "nl", "WKIngram": "wk", "LocalIngram": "local"}
LOGGER = logging.getLogger("relation_group_experts")
sys.path.insert(0, str(ROOT))

from ultra import tasks, util
from ultra.models import Ultra


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def new_model(cfg):
    return Ultra(copy.deepcopy(cfg.model.relation_model), copy.deepcopy(cfg.model.entity_model))


def resolve_data_root(cfg, override, saved_root):
    if override is not None:
        return override.expanduser().resolve()
    relative = Path("ingram") / INGRAM_FAMILIES[cfg.dataset["class"]] / str(cfg.dataset.version)
    candidates = [DATA_ROOT]
    if saved_root is not None:
        candidates.insert(0, Path(saved_root).expanduser())
    for root in candidates:
        if (root / relative / "raw" / "inference_graph.txt").is_file():
            return root.resolve()
    return candidates[0].resolve()


def experiment_config(args):
    cfg = util.load_config(str(ROOT / "config/inductive/inference.yaml"), {
        "dataset": args.dataset, "version": args.version, "epochs": 0,
        "bpe": "null", "gpus": [0], "ckpt": json.dumps(str(args.checkpoint)),
    })
    cfg.train.batch_size = 512
    cfg.task.metric = [*cfg.task.metric, "log-discount"]
    return cfg


def prepare_data(cfg, device, validation_filter):
    """Use the original InGram message graph for both VALID and TEST."""
    dataset = util.build_dataset(cfg)
    valid, test = dataset[1], dataset[2]
    if not (torch.equal(valid.edge_index, test.edge_index) and torch.equal(valid.edge_type, test.edge_type)):
        raise ValueError("Expected VALID and TEST to share the original message graph")
    if valid.target_edge_type.numel() == 0 or test.target_edge_type.numel() == 0:
        raise ValueError("VALID and TEST targets must both be nonempty")
    def filter_graph(*targets):
        return Data(
            edge_index=torch.cat((valid.edge_index, *(split.target_edge_index for split in targets)), dim=1),
            edge_type=torch.cat((valid.edge_type, *(split.target_edge_type for split in targets))),
            num_nodes=test.num_nodes,
        ).to(device)

    test_filtered = filter_graph(valid, test)
    valid_filtered = filter_graph(valid) if validation_filter == "valid-only" else test_filtered
    return valid.to(device), test.to(device), valid_filtered, test_filtered


def relation_rows(data):
    return {int(r): (data.target_edge_type == r).nonzero(as_tuple=True)[0]
            for r in data.target_edge_type.unique(sorted=True)}


def restrict_targets(data, rows):
    """Keep original message edges; select only target triples for this relation."""
    subset = copy.copy(data)
    subset.target_edge_index = data.target_edge_index[:, rows]
    subset.target_edge_type = data.target_edge_type[rows]
    return subset


def both_directions(rows, num_triples):
    return torch.cat((rows, rows + num_triples))


def relation_names(cfg):
    """Resolve IDs using InGram's message/valid/test vocabulary construction order."""
    family = INGRAM_FAMILIES.get(cfg.dataset["class"])
    if family is None:
        return {}
    raw = Path(cfg.dataset.root).expanduser() / "ingram" / family / str(cfg.dataset.version) / "raw"
    paths = [raw / name for name in ("inference_graph.txt", "inf_valid.txt", "inf_test.txt")]
    if any(not path.is_file() for path in paths):
        return {}
    vocab = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                _, name, _ = line.split()
                vocab.setdefault(name, len(vocab))
    return {index: name for name, index in vocab.items()}


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features), requires_grad=False)
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank), requires_grad=False)
        # A random, B zero: the initial adapter exactly preserves the checkpoint.
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)



class LowRankUpdate(nn.Module):
    def __init__(self, weight, rank, alpha):
        super().__init__()
        self.shape = tuple(weight.shape)
        rows = weight.shape[0] if weight.ndim else 1
        columns = weight.numel() // rows
        self.rank = rank
        self.scale = alpha / self.rank
        self.A = nn.Parameter(weight.new_empty(self.rank, columns), requires_grad=False)
        self.B = nn.Parameter(weight.new_zeros(rows, self.rank), requires_grad=False)
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, original):
        return original + (self.scale * (self.B @ self.A)).reshape(self.shape)


class ExpertLoRA:
    """Keep the original Linear, Embedding and LayerNorm factor order."""

    def __init__(self, model, rank, alpha, linear_sigma, embedding_sigma, layernorm_sigma):
        model.requires_grad_(False)
        self.layers = {}
        modules = list(model.named_modules())
        scales = []

        def register(path, update, sigma):
            self.layers[path] = update
            scales.extend((sigma, sigma))

        for path, module in modules:
            if isinstance(module, nn.Linear):
                owner, _, name = path.rpartition(".")
                update = LoRALinear(module, rank, alpha)
                setattr(model.get_submodule(owner), name, update)
                register(f"{path}.weight", update, linear_sigma)
        for path, module in modules:
            if isinstance(module, nn.Embedding):
                update = LowRankUpdate(module.weight, rank, alpha)
                parametrize.register_parametrization(module, "weight", update)
                register(f"{path}.weight", update, embedding_sigma)
        for path, module in modules:
            if isinstance(module, nn.LayerNorm):
                for name, weight in list(module.named_parameters(recurse=False)):
                    update = LowRankUpdate(weight, rank, alpha)
                    parametrize.register_parametrization(module, name, update)
                    register(f"{path}.{name}", update, layernorm_sigma)

        self.parameters = [factor for update in self.layers.values() for factor in (update.A, update.B)]
        self.lengths = [factor.numel() for factor in self.parameters]
        self.dimension = sum(self.lengths)
        self.center = torch.cat([factor.detach().flatten().cpu() for factor in self.parameters]).double().numpy()
        self.scales = np.repeat(scales, self.lengths)

    @torch.no_grad()
    def set_vector(self, vector):
        decoded = self.center + self.scales * vector
        offset = 0
        for factor, length in zip(self.parameters, self.lengths, strict=True):
            values = torch.as_tensor(decoded[offset:offset + length], device=factor.device, dtype=factor.dtype)
            factor.copy_(values.view_as(factor))
            offset += length

    def adapter_state(self):
        return {
            path: {
                "A": layer.A.detach().cpu().clone(),
                "B": layer.B.detach().cpu().clone(),
                "scale": layer.scale,
                "shape": tuple(layer.base.weight.shape) if isinstance(layer, LoRALinear) else layer.shape,
                "rank": layer.A.shape[0],
            }
            for path, layer in self.layers.items()
        }


def initialize_adapter(cfg, device, args):
    model = new_model(cfg)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    adapter = ExpertLoRA(
        model, args.rank, args.alpha, args.linear_sigma, args.embedding_sigma, args.layernorm_sigma,
    )
    state = {"base_checkpoint": str(args.checkpoint), "rank": args.rank, "alpha": args.alpha}
    return model, adapter, state


@dataclass
class ValidationScores:
    ranks: torch.Tensor
    negatives: torch.Tensor


@torch.no_grad()
def evaluate_valid(cfg, model, data, filtered):
    """Return filtered ranks in tail-then-head order."""
    triplets = torch.cat((data.target_edge_index, data.target_edge_type[None]), dim=0).t()
    ranks = ([], [])
    negatives = ([], [])
    model.eval()
    for batch in triplets.split(cfg.train.batch_size):
        tail_batch, head_batch = tasks.all_negative(data, batch)
        tail_mask, head_mask = tasks.strict_negative_mask(filtered, batch)
        for side, (candidates, mask, target) in enumerate((
            (tail_batch, tail_mask, batch[:, 1]), (head_batch, head_mask, batch[:, 0]),
        )):
            scores = model(data, candidates)
            ranks[side].append(tasks.compute_ranking(scores, target, mask))
            negatives[side].append(mask.sum(1))
    return ValidationScores(torch.cat(ranks[0] + ranks[1]), torch.cat(negatives[0] + negatives[1]))


def metrics_from_ranks(cfg, ranking, num_negative, tail_ranking, num_tail_neg, *, include_tail=True):
    """Compute standard filtered ranking metrics from already evaluated ranks."""
    metrics = {}
    for metric in cfg.task.metric:
        if "-tail" in metric:
            _metric_name, direction = metric.rsplit("-", 1)
            if direction != "tail":
                raise ValueError("Only tail metric is supported in this mode")
            if not include_tail:
                continue
            _ranking = tail_ranking
            _num_neg = num_tail_neg
        else:
            _ranking = ranking
            _num_neg = num_negative
            _metric_name = metric

        if _metric_name == "mr":
            score = _ranking.float().mean()
        elif _metric_name == "mrr":
            score = (1 / _ranking.float()).mean()
        elif _metric_name == "log-discount":
            score = (_ranking.float().add(1).log2().reciprocal()).mean()
        elif _metric_name.startswith("hits@"):
            values = _metric_name[5:].split("_")
            threshold = int(values[0])
            if len(values) > 1:
                num_sample = int(values[1])
                fp_rate = (_ranking - 1).float() / _num_neg
                score = 0
                for i in range(threshold):
                    num_comb = math.factorial(num_sample - 1) / \
                               math.factorial(i) / math.factorial(num_sample - i - 1)
                    score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
                score = score.mean()
            else:
                score = (_ranking <= threshold).float().mean()
        metrics[metric] = score
    return metrics


def score_metrics(cfg, scores, rows):
    half = rows.numel() // 2
    ranks, negatives = scores.ranks[rows], scores.negatives[rows]
    return {k: float(v) for k, v in metrics_from_ranks(
        cfg, ranks, negatives, ranks[:half], negatives[:half],
    ).items()}


def all_metrics(cfg, scores):
    rows = torch.arange(scores.ranks.numel(), device=scores.ranks.device)
    return score_metrics(cfg, scores, rows)


def relation_embeddings(model, data, relation_ids):
    """Encode each original relation and its inverse using the message relation graph."""
    model.eval()
    ids = torch.as_tensor(relation_ids, dtype=torch.long, device=data.edge_type.device)
    inverse_offset = data.num_relations // 2
    embeddings = []
    for batch in ids.split(32):
        representations = model.relation_model(data.relation_graph, query=batch)
        positions = torch.arange(batch.numel(), device=batch.device)
        features = torch.cat((
            representations[positions, batch],
            representations[positions, batch + inverse_offset],
        ), dim=1)
        embeddings.append(torch.nn.functional.normalize(features, dim=1).double().cpu().numpy())
    return np.concatenate(embeddings)


def nearest_experts(embeddings, centers):
    distances = np.square(embeddings[:, None, :] - centers[None, :, :]).sum(axis=2)
    return distances.argmin(axis=1).tolist()


def fit_embedding_groups(model, valid, relation_ids, args):
    from sklearn.cluster import KMeans

    embeddings = relation_embeddings(model, valid, relation_ids)
    centers = KMeans(n_clusters=args.num_experts, n_init=10, random_state=args.seed).fit(embeddings).cluster_centers_
    labels = nearest_experts(embeddings, centers)
    if len(set(labels)) != args.num_experts:
        raise ValueError("Relation embeddings produced fewer than the requested number of nonempty experts")
    return dict(zip(relation_ids, labels, strict=True)), centers.tolist()


def grouped_rows(partitions, routes, groups):
    members = {group: [] for group in groups}
    for relation, rows in partitions.items():
        if relation in routes:
            members[routes[relation]].append(rows)
    return {group: torch.cat(rows).sort().values for group, rows in members.items() if rows}


def candidate_scores(ranks):
    """Score the CMA-ES update by log-discount and select checkpoints by VALID MRR."""
    ranks = ranks.float()
    return float(ranks.reciprocal().mean()), float(ranks.add(1).log2().reciprocal().mean())


def search(adapter, evaluate, generations, population, seed, on_best, on_generation):
    """Search the same LoRA coordinates and retain the candidate with highest VALID MRR."""

    def scores():
        mrr, fitness = evaluate()
        if not (math.isfinite(mrr) and math.isfinite(fitness)):
            raise ValueError("Non-finite VALID MRR or search fitness")
        return mrr, fitness

    best_vector = np.zeros(adapter.dimension)
    best_mrr, _ = scores()
    on_best(0)
    import cma

    options = {
        "seed": seed, "popsize": population, "maxiter": generations,
        "CMA_diagonal": True, "verbose": -9, "verb_log": 0,
    }
    if population == 2:
        # Keep mirrored samples together within a population.
        options["CMA_mirrormethod"] = 0
    strategy = cma.CMAEvolutionStrategy(best_vector, 1.0, options)

    for generation in range(1, generations + 1):
        candidates = strategy.ask()
        mrr_scores, fitness_scores = [], []
        for vector in candidates:
            adapter.set_vector(vector)
            mrr, fitness = scores()
            mrr_scores.append(mrr)
            fitness_scores.append(fitness)
            if mrr > best_mrr:
                best_mrr, best_vector = mrr, vector.copy()
                on_best(generation)
        strategy.tell(candidates, [-fitness for fitness in fitness_scores])
        row = {
            "generation": generation, "valid_mrr": mrr_scores, "best_valid_mrr": best_mrr,
            "sigma": float(strategy.sigma),
            "fitness_name": "log-discount", "fitness_scores": fitness_scores,
            "search_log_discount": fitness_scores,
        }
        on_generation(row)
    adapter.set_vector(best_vector)
    stop = strategy.stop()
    return best_mrr, {str(key): str(value) for key, value in stop.items()}


def train_group(cfg, model, adapter, state, data, filtered, group, members, args, output):
    adapter.set_vector(np.zeros(adapter.dimension))
    latest = initial = selected = None
    best_generation = 0

    def evaluate():
        nonlocal latest
        latest = evaluate_valid(cfg, model, data, filtered)
        return candidate_scores(latest.ranks)

    def on_best(generation):
        nonlocal initial, selected, best_generation
        if generation == 0:
            initial = latest
        selected, best_generation = latest, generation

    with (output / f"expert-{group}.jsonl").open("w") as history:
        def record(row):
            history.write(json.dumps(row) + "\n")
            history.flush()

        best, stop = search(
            adapter, evaluate, args.generations, args.population_size, args.seed, on_best, record,
        )

    checkpoint = output / f"expert-{group}.pth"
    torch.save({
        **state, "adapter": adapter.adapter_state(), "expert_id": group, "relation_ids": members,
        "objective": "mrr", "fitness": "log-discount", "search_method": "cma",
        "generation": best_generation, "valid_mrr": best,
    }, checkpoint)
    report = {
        "relation_ids": members, "valid_triples": data.target_edge_type.numel(),
        "generations_completed": args.generations, "best_generation": best_generation,
        "candidates_evaluated": args.generations * args.population_size,
        "baseline_valid_metrics": all_metrics(cfg, initial),
        "selected_valid_metrics": all_metrics(cfg, selected), "stop": stop,
    }
    return checkpoint, selected, report


def scatter_group(ranks, baseline, group_scores, rows, num_triples):
    indices = both_directions(rows, num_triples)
    if not torch.equal(group_scores.negatives, baseline.negatives[indices]):
        raise RuntimeError("Filtered candidate counts changed after grouping targets")
    ranks[indices] = group_scores.ranks


@torch.no_grad()
def install_expert(adapter, checkpoint, expert_id):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["expert_id"] != expert_id or set(saved["adapter"]) != set(adapter.layers):
        raise ValueError(f"Checkpoint does not match expert {expert_id}: {checkpoint}")
    for name, layer in adapter.layers.items():
        factors = saved["adapter"][name]
        if factors["scale"] != layer.scale or factors["A"].shape != layer.A.shape or factors["B"].shape != layer.B.shape:
            raise ValueError(f"Adapter shape or scale mismatch for {name}: {checkpoint}")
        layer.A.copy_(factors["A"])
        layer.B.copy_(factors["B"])


def resolve_fallback(cfg, override, fallback_root):
    family = cfg.dataset["class"]
    version = str(cfg.dataset.version)
    label = f"{family.removesuffix('Ingram')}-{version}"
    if override is not None:
        candidates = [override.expanduser().resolve()]
        directories = candidates
    else:
        roots = [fallback_root.expanduser().resolve()] if fallback_root is not None else [
            ROOT / FALLBACK_DIR,
        ]
        directories = [root / label for root in roots]
        candidates = [
            path.parent for directory in directories
            for path in sorted(directory.glob("*/results.json"), reverse=True)
        ]

    for run in candidates:
        checkpoint = run / "model_best.pth"
        if not (run / "run.json").is_file() or not checkpoint.is_file():
            continue
        meta = read_json(run / "run.json")
        saved = meta["config"]
        training = meta.get("arguments", {})
        if (saved["dataset"]["class"] == family and str(saved["dataset"]["version"]) == version
                and saved["model"] == cfg.model
                and training.get("fitness") == "log-discount" and training.get("objective") == "mrr"):
            return checkpoint
    where = ", ".join(map(str, directories))
    raise ValueError(f"No compatible Log-Discount/MRR single LoRA for {label} in {where}; use --fallback-run")


def evaluate_test(cfg, model, adapter, data, filtered, routing, expert_dir, fallback_run, fallback_root,
                  *, pretrained_fallback=False):
    valid_routes = {int(relation): group for relation, group in routing["relation_to_expert"].items()}
    checkpoints = routing["expert_checkpoints"]
    partitions = relation_rows(data)
    num_triples = data.target_edge_type.numel()
    adapter.set_vector(np.zeros(adapter.dimension))
    centers = routing.get("embedding_centers")
    routes = valid_routes
    saved_test_routes = routing.get("test_relation_to_expert")
    if saved_test_routes is not None:
        routes = {int(relation): group for relation, group in saved_test_routes.items()}
    elif centers is not None:
        message_relations = set(data.edge_type.unique().tolist())
        supported = [relation for relation in partitions if relation in message_relations]
        routes = {}
        if supported:
            embeddings = relation_embeddings(model, data, supported)
            labels = nearest_experts(embeddings, np.asarray(centers))
            routes = dict(zip(supported, labels, strict=True))
    groups = grouped_rows(partitions, routes, map(int, checkpoints))
    baseline = evaluate_valid(cfg, model, data, filtered)
    ranks = baseline.ranks.clone()
    for group, rows in groups.items():
        install_expert(adapter, expert_dir / checkpoints[str(group)], group)
        scores = evaluate_valid(cfg, model, restrict_targets(data, rows), filtered)
        scatter_group(ranks, baseline, scores, rows, num_triples)

    routed = ValidationScores(ranks, baseline.negatives)
    covered = sum(rows.numel() for rows in groups.values())
    result = {
        "baseline_test_metrics": all_metrics(cfg, baseline),
        "pretrained_fallback_test_metrics": all_metrics(cfg, routed),
        "test_expert_triples": covered,
        "test_single_lora_triples": 0 if pretrained_fallback else num_triples - covered,
        "test_pretrained_fallback_triples": num_triples - covered if pretrained_fallback else 0,
        "test_expert_triples_by_id": {group: rows.numel() for group, rows in groups.items()},
    }
    if covered < num_triples and not pretrained_fallback:
        missing_rows = torch.cat([rows for relation, rows in partitions.items() if relation not in routes])
        missing_rows = missing_rows.sort().values
        missing_directions = both_directions(missing_rows, num_triples)
        checkpoint = resolve_fallback(cfg, fallback_run, fallback_root)
        LOGGER.info("TEST fallback %s", checkpoint)
        fallback_model = new_model(cfg)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        fallback_model.load_state_dict(saved["model"], strict=True)
        fallback_model.to(ranks.device).eval()
        scores = evaluate_valid(cfg, fallback_model, restrict_targets(data, missing_rows), filtered)
        scatter_group(ranks, baseline, scores, missing_rows, num_triples)
        result["fallback_checkpoint"] = str(checkpoint)
        result["fallback_subset_metrics"] = {
            "pretrained": score_metrics(cfg, baseline, missing_directions),
            "single_lora": all_metrics(cfg, scores),
        }
    result["routed_test_metrics"] = all_metrics(cfg, routed)
    if centers is not None:
        unseen = [relation for relation in partitions if relation not in valid_routes]
        result["test_relation_to_expert"] = routes
        result["test_unseen_relation_triples"] = sum(partitions[relation].numel() for relation in unseen)
        result["test_unseen_expert_triples"] = sum(partitions[relation].numel() for relation in unseen
                                                  if relation in routes)
        if unseen:
            rows = torch.cat([partitions[relation] for relation in unseen]).sort().values
            indices = both_directions(rows, num_triples)
            result["test_unseen_relation_metrics"] = score_metrics(cfg, routed, indices)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=INGRAM_FAMILIES)
    parser.add_argument("--version")
    parser.add_argument("--checkpoint", "--ckpt", type=Path, help="Override the base checkpoint")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--eval-run", type=Path, help="Evaluate an existing expert run without training")
    parser.add_argument("--validation-filter", choices=("all-known", "valid-only"),
                        help="Default to the saved protocol, or all-known for legacy runs and fresh runs")
    parser.add_argument("--fallback-run", type=Path, help="Override the saved single LoRA used for unmatched relations")
    parser.add_argument("--fallback-root", type=Path, help="Root of saved per-dataset single LoRA runs")
    parser.add_argument("--pretrained-fallback", action="store_true",
                        help="Use the base model for TEST queries without an expert route")
    parser.add_argument("--data-root", type=Path, help="Root of the InGram dataset cache")
    parser.add_argument("--batch-size", type=int, help="Evaluation batch size; default: 512 for a fresh run")
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--grouping", choices=("embedding",), default="embedding")
    parser.add_argument("--generations", type=int, default=75)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--linear-sigma", type=float, default=0.03)
    parser.add_argument("--embedding-sigma", type=float, default=0.1)
    parser.add_argument("--layernorm-sigma", type=float, default=0.03)
    parser.add_argument("--eval-test", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.generations is not None and args.generations < 1:
        parser.error("generations must be positive")
    if args.population_size is not None and args.population_size < 2:
        parser.error("population-size must be at least 2")
    if args.rank is not None and args.rank < 1:
        parser.error("rank must be positive")
    if min(args.num_experts, args.seed) < 1:
        parser.error("num-experts and seed must be positive")
    scales = (args.alpha, args.linear_sigma, args.embedding_sigma, args.layernorm_sigma)
    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in scales):
        parser.error("alpha and group sigmas must be finite and positive")
    if args.eval_run is not None and not args.eval_test:
        parser.error("--eval-run requires TEST evaluation")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size must be positive")
    return args


def main():
    args = parse_args()
    if util.get_world_size() != 1:
        raise ValueError("Use one process and one device")
    expert_dir = args.eval_run.expanduser().resolve() if args.eval_run is not None else None
    settings = args
    saved_root = None
    if expert_dir is not None:
        saved = read_json(expert_dir / "run.json")
        cfg = EasyDict(saved["config"])
        saved_root = cfg.dataset.root
        args.validation_filter = args.validation_filter or saved["arguments"].get("validation_filter")
        settings = SimpleNamespace(**saved["arguments"])
        settings.checkpoint = (args.checkpoint or Path(saved["checkpoint"])).expanduser().resolve()
    else:
        args.dataset = args.dataset or "NLIngram"
        args.version = args.version or "0"
        args.checkpoint = (args.checkpoint or DEFAULT_CHECKPOINT).expanduser().resolve()
        cfg = experiment_config(args)
    args.validation_filter = args.validation_filter or "all-known"
    cfg.checkpoint = str(settings.checkpoint)
    cfg.dataset.root = str(resolve_data_root(cfg, args.data_root, saved_root))
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    device = torch.device(args.device) if args.device is not None else util.get_device(cfg)
    torch.manual_seed(settings.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    valid, test, valid_filtered, test_filtered = prepare_data(cfg, device, args.validation_filter)
    partitions = relation_rows(valid)
    if expert_dir is None and not 1 <= args.num_experts <= len(partitions):
        raise ValueError(f"num-experts must be between 1 and the {len(partitions)} VALID relations")
    output = args.save_path.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    adapters = output / "adapters"
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "log.txt")])
    LOGGER.info("Data root: %s", cfg.dataset.root)
    LOGGER.info("Base checkpoint: %s", settings.checkpoint)
    LOGGER.info("CMA-ES, log-discount fitness, VALID filter: %s", args.validation_filter)
    model, adapter, state = initialize_adapter(cfg, device, settings)
    run_arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if expert_dir is not None:
        run_arguments.update(dataset=cfg.dataset["class"], version=str(cfg.dataset.version),
                             checkpoint=str(settings.checkpoint))
    write_json(output / "run.json", {
        "arguments": run_arguments,
        "config": cfg, "checkpoint": state["base_checkpoint"], "objective": "mrr",
        "fitness": "log-discount",
    })
    if expert_dir is not None:
        routing = read_json(expert_dir / "routing.json")
        pretrained_fallback = args.pretrained_fallback or (
            routing.get("fallback") == "pretrained" and args.fallback_run is None and args.fallback_root is None
        )
        result = evaluate_test(
            cfg, model, adapter, test, test_filtered, routing, expert_dir, args.fallback_run, args.fallback_root,
            pretrained_fallback=pretrained_fallback,
        )
        active_experts = len(routing["expert_checkpoints"])
        result.update(expert_run=str(expert_dir), num_experts=routing.get("num_experts", active_experts),
                      num_active_experts=active_experts, routing_file=str(expert_dir / "routing.json"))
        write_json(output / "results.json", result)
        LOGGER.info("TEST expert-routed %s", result["routed_test_metrics"])
        LOGGER.info("Finished: %s", output)
        return

    adapters.mkdir()
    LOGGER.info("Dataset %s-%s, %d VALID relations, %d experts, %s grouping",
                args.dataset, args.version, len(partitions), args.num_experts, args.grouping)
    baseline = evaluate_valid(cfg, model, valid, valid_filtered)
    started = perf_counter()
    routes, centers = fit_embedding_groups(model, valid, list(partitions), args)
    grouping_seconds = perf_counter() - started
    names = relation_names(cfg)
    groups = grouped_rows(partitions, routes, range(args.num_experts))
    routing = {
        "num_experts": args.num_experts, "relation_to_expert": routes, "relation_names": {relation: names.get(relation) for relation in routes},
        "expert_checkpoints": {group: f"adapters/expert-{group}.pth" for group in groups},
        "fallback": "pretrained" if args.pretrained_fallback else "single_lora",
    }
    routing["embedding_centers"] = centers
    routing_path = output / "routing.json"
    write_json(routing_path, routing)

    ranks = baseline.ranks.clone()
    reports = {}
    started = perf_counter()
    for group, rows in groups.items():
        members = [relation for relation in partitions if routes[relation] == group]
        LOGGER.info("Expert %d/%d: %d relations, %d VALID triples, %d generations",
                    group + 1, args.num_experts, len(members), len(rows), args.generations)
        checkpoint, scores, reports[group] = train_group(
            cfg, model, adapter, state, restrict_targets(valid, rows), valid_filtered,
            group, members, args, adapters,
        )
        reports[group]["checkpoint"] = str(checkpoint.relative_to(output))
        scatter_group(ranks, baseline, scores, rows, valid.target_edge_type.numel())

    routed = ValidationScores(ranks, baseline.negatives)
    result = {
        "num_experts": args.num_experts, "num_active_experts": len(groups),
        "grouping": args.grouping, "search_method": "cma",
        "validation_filter": args.validation_filter, "fitness": "log-discount",
        "adapter_parameters_per_expert": adapter.dimension,
        "grouping_seconds": grouping_seconds, "training_seconds": perf_counter() - started,
        "baseline_valid_metrics": all_metrics(cfg, baseline), "routed_valid_metrics": all_metrics(cfg, routed),
        "experts": reports, "routing_file": routing_path.name,
    }
    if args.eval_test:
        result.update(evaluate_test(
            cfg, model, adapter, test, test_filtered, read_json(routing_path), output, args.fallback_run, args.fallback_root,
            pretrained_fallback=args.pretrained_fallback,
        ))
        LOGGER.info("TEST pretrained %s", result["baseline_test_metrics"])
        LOGGER.info("TEST expert-routed %s", result["routed_test_metrics"])
    write_json(output / "results.json", result)
    LOGGER.info("Finished: %s", output)


if __name__ == "__main__":
    main()
