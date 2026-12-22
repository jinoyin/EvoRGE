"""Train and evaluate relation-group LoRA experts for TRIX entity prediction with diagonal CMA-ES."""

import argparse
import copy
from dataclasses import dataclass
import hashlib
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
DEFAULT_CHECKPOINT = ROOT / "ckpts" / "model_epoch_4.pth"
INFERENCE_SPLITS = ("inference_graph.txt", "inf_valid.txt", "inf_test.txt")
INGRAM_FAMILIES = {"FBIngram": "fb", "NLIngram": "nl", "WKIngram": "wk", "LocalIngram": "local"}
LOGGER = logging.getLogger("relation_group_experts")

sys.path.insert(0, str(ROOT / "src"))

from trix import tasks, util
from trix.models_entity import TRIX


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def new_model(cfg):
    return TRIX(
        rel_model_cfg=copy.deepcopy(cfg.model.relation_model),
        entity_model_1_cfg=copy.deepcopy(cfg.model.entity_model_1),
        entity_model_2_cfg=copy.deepcopy(cfg.model.entity_model_2),
    )


def experiment_config(args):
    cfg = util.load_config(str(ROOT / "config/run_entity_inductive.yaml"), {
        "dataset": args.dataset, "version": json.dumps(str(args.version)), "epochs": 0,
        "bpe": "null", "gpus": [0], "ckpt": json.dumps(str(args.checkpoint)),
    })
    cfg.task.metric = [*cfg.task.metric, "log-discount"]
    return cfg


def inference_raw_dir(cfg, root):
    return Path(root).expanduser() / "ingram" / INGRAM_FAMILIES[cfg.dataset["class"]] / str(cfg.dataset.version) / "raw"


def resolve_data_root(cfg, override, saved_root):
    if override is not None:
        candidates = [override]
    else:
        candidates = [DATA_ROOT]
        if saved_root is not None:
            candidates.insert(0, Path(saved_root))
    for root in candidates:
        raw = inference_raw_dir(cfg, root)
        if all((raw / name).is_file() for name in INFERENCE_SPLITS):
            return root.expanduser().resolve()
    locations = ", ".join(str(inference_raw_dir(cfg, root)) for root in candidates)
    raise FileNotFoundError(f"InGram MSG, VALID and TEST files are required in {locations}; use --data-root")


def prepare_data(cfg, device):
    """Build TRIX relation adjacency from MSG with InGram's native ID order."""
    raw = inference_raw_dir(cfg, cfg.dataset.root)
    entities, relations = {}, {}
    splits = []
    for name in INFERENCE_SPLITS:
        rows = []
        with (raw / name).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    head, relation, tail = line.split()
                    rows.append((entities.setdefault(head, len(entities)),
                                 entities.setdefault(tail, len(entities)),
                                 relations.setdefault(relation, len(relations))))
        if not rows:
            raise ValueError(f"Empty InGram split: {raw / name}")
        splits.append(torch.tensor(rows, dtype=torch.long))

    message, valid, test = splits
    msg_index, msg_type = message[:, :2].T, message[:, 2]
    graph = Data(
        edge_index=torch.cat((msg_index, msg_index.flip(0)), dim=1),
        edge_type=torch.cat((msg_type, msg_type + len(relations))),
        num_nodes=len(entities), num_relations=2 * len(relations),
    )
    graph = tasks.build_relation_graph(graph).to(device)
    valid_graph, test_graph = copy.copy(graph), copy.copy(graph)
    for data, targets in ((valid_graph, valid), (test_graph, test)):
        data.target_edge_index = targets[:, :2].T.to(device)
        data.target_edge_type = targets[:, 2].to(device)
    filtered = Data(
        edge_index=torch.cat((graph.edge_index, valid_graph.target_edge_index, test_graph.target_edge_index), dim=1),
        edge_type=torch.cat((graph.edge_type, valid_graph.target_edge_type, test_graph.target_edge_type)),
        num_nodes=graph.num_nodes,
    )
    return valid_graph, test_graph, filtered, {index: name for name, index in relations.items()}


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
    state = {
        "base_checkpoint": str(args.checkpoint),
        "base_checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "dataset": cfg.dataset["class"], "version": str(cfg.dataset.version),
        "rank": args.rank, "alpha": args.alpha,
    }
    LOGGER.info("LoRA targets: %d; CMA dimension: %d", len(adapter.layers), adapter.dimension)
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


def relation_embeddings(model, data, relation_ids, max_anchors):
    """Pool TRIX's contextual forward/inverse relation features over fixed MSG heads."""
    model.eval()
    offset = data.num_relations // 2
    heads_by_relation = {}
    for head, relation in zip(data.edge_index[0].tolist(), data.edge_type.tolist(), strict=True):
        if relation < offset:
            heads_by_relation.setdefault(relation, set()).add(head)
    message_heads = sorted(set().union(*heads_by_relation.values()))
    if not message_heads:
        raise ValueError("Cannot extract relation embeddings from empty MSG")

    queries, counts = [], []
    for relation in relation_ids:
        heads = sorted(heads_by_relation.get(relation, message_heads))
        if len(heads) > max_anchors:
            positions = np.linspace(0, len(heads) - 1, max_anchors, dtype=int)
            heads = [heads[index] for index in positions]
        counts.append(len(heads))
        # The single candidate is a placeholder. TRIX's relation output uses the head and relation.
        queries.extend((head, head, relation) for head in heads)

    representations = []
    queries = torch.tensor(queries, dtype=torch.long, device=data.edge_type.device)
    for batch in queries.split(16):
        relation = batch[:, 2]
        context = model.relation(data, batch[:, None, :])
        rows = torch.arange(len(batch), device=batch.device)
        features = torch.cat((context[rows, relation], context[rows, relation + offset]), dim=1)
        representations.append(features.double().cpu())
    pooled = torch.stack([features.mean(dim=0) for features in torch.cat(representations).split(counts)])
    return F.normalize(pooled, dim=1).numpy()


def nearest_experts(embeddings, centers):
    distances = np.square(embeddings[:, None, :] - centers[None, :, :]).sum(axis=2)
    return distances.argmin(axis=1).tolist()


def fit_embedding_groups(model, valid, relation_ids, args):
    from sklearn.cluster import KMeans

    embeddings = relation_embeddings(model, valid, relation_ids, args.embedding_anchors)
    centers = KMeans(n_clusters=args.num_experts, n_init=10, random_state=args.seed).fit(embeddings).cluster_centers_
    labels = nearest_experts(embeddings, centers)
    if len(set(labels)) != args.num_experts:
        raise ValueError("Relation embeddings produced fewer than the requested number of nonempty experts")
    return dict(zip(relation_ids, labels, strict=True)), centers.tolist()


def grouped_rows(partitions, routes, count):
    members = {group: [] for group in range(count)}
    for relation, rows in partitions.items():
        if relation in routes:
            members[routes[relation]].append(rows)
    return {group: torch.cat(rows).sort().values for group, rows in members.items() if rows}


def search(adapter, evaluate, generations, population, seed, on_best, on_generation):
    """Advance CMA-ES by log-discount and retain the candidate with highest VALID MRR."""
    import cma

    def scores():
        mrr, fitness = evaluate()
        if not (math.isfinite(mrr) and math.isfinite(fitness)):
            raise ValueError("Non-finite VALID MRR or log-discount")
        return mrr, fitness

    best_vector = np.zeros(adapter.dimension)
    best_mrr, _ = scores()
    on_best(0)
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
        on_generation({
            "generation": generation, "valid_mrr": mrr_scores, "best_valid_mrr": best_mrr,
            "sigma": float(strategy.sigma), "search_log_discount": fitness_scores,
        })
    adapter.set_vector(best_vector)
    return best_mrr, {str(key): str(value) for key, value in strategy.stop().items()}


def train_group(cfg, model, adapter, state, data, filtered, group, members, args, output):
    adapter.set_vector(np.zeros(adapter.dimension))
    latest = initial = selected = None
    best_generation = 0

    def evaluate():
        nonlocal latest
        latest = evaluate_valid(cfg, model, data, filtered)
        ranks = latest.ranks.float()
        return float(ranks.reciprocal().mean()), float(ranks.add(1).log2().reciprocal().mean())

    def on_best(generation):
        nonlocal initial, selected, best_generation
        if generation == 0:
            initial = latest
        selected, best_generation = latest, generation

    name = f"expert-{group}" if group is not None else "single-lora"
    with (output / f"{name}.jsonl").open("w") as history:
        def record(row):
            history.write(json.dumps(row) + "\n")
            history.flush()

        best, stop = search(
            adapter, evaluate, args.generations, args.population_size, args.seed, on_best, record,
        )

    checkpoint = output / f"{name}.pth"
    torch.save({
        **state, "adapter": adapter.adapter_state(), "expert_id": group, "relation_ids": members,
        "objective": "mrr", "fitness": "log-discount", "generation": best_generation, "valid_mrr": best,
    }, checkpoint)
    report = {
        "relation_ids": members, "valid_triples": data.target_edge_type.numel(),
        "generations_completed": args.generations, "best_generation": best_generation,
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
def install_expert(adapter, checkpoint, expert_id, state):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if any(saved.get(key) != state[key] for key in ("base_checkpoint_sha256", "dataset", "version")):
        raise ValueError(f"Adapter was trained with a different base checkpoint or dataset: {checkpoint}")
    if saved["expert_id"] != expert_id or set(saved["adapter"]) != set(adapter.layers):
        raise ValueError(f"Checkpoint does not match expert {expert_id}: {checkpoint}")
    for name, layer in adapter.layers.items():
        factors = saved["adapter"][name]
        if factors["scale"] != layer.scale or factors["A"].shape != layer.A.shape or factors["B"].shape != layer.B.shape:
            raise ValueError(f"Adapter shape or scale mismatch for {name}: {checkpoint}")
        layer.A.copy_(factors["A"])
        layer.B.copy_(factors["B"])


def resolve_fallback(cfg, model, adapter, state, valid, filtered, args, expert_dir):
    fallback_dir = args.fallback_run.expanduser().resolve() if args.fallback_run else expert_dir
    checkpoint = fallback_dir / "adapters" / "single-lora.pth"
    if checkpoint.is_file():
        return checkpoint
    if args.eval_run is not None or args.fallback_run is not None:
        raise FileNotFoundError(f"Expected a TRIX single-LoRA adapter at {checkpoint}")

    LOGGER.info("Training a single TRIX LoRA on all VALID queries for unmatched TEST relations")
    relations = valid.target_edge_type.unique(sorted=True).tolist()
    checkpoint, _, report = train_group(
        cfg, model, adapter, state, valid, filtered, None, relations, args, expert_dir / "adapters",
    )
    write_json(expert_dir / "single_lora.json", report)
    return checkpoint


def evaluate_test(cfg, model, adapter, state, valid, data, filtered, routing, expert_dir, args):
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
            embeddings = relation_embeddings(model, data, supported, routing["embedding_anchors"])
            labels = nearest_experts(embeddings, np.asarray(centers))
            routes = dict(zip(supported, labels, strict=True))
    groups = grouped_rows(partitions, routes, len(checkpoints))
    baseline = evaluate_valid(cfg, model, data, filtered)
    ranks = baseline.ranks.clone()
    for group, rows in groups.items():
        install_expert(adapter, expert_dir / checkpoints[str(group)], group, state)
        scores = evaluate_valid(cfg, model, restrict_targets(data, rows), filtered)
        scatter_group(ranks, baseline, scores, rows, num_triples)

    routed = ValidationScores(ranks, baseline.negatives)
    covered = sum(rows.numel() for rows in groups.values())
    result = {
        "baseline_test_metrics": all_metrics(cfg, baseline),
        "pretrained_fallback_test_metrics": all_metrics(cfg, routed),
        "test_expert_triples": covered,
        "test_single_lora_triples": num_triples - covered,
        "test_expert_triples_by_id": {group: rows.numel() for group, rows in groups.items()},
    }
    if covered < num_triples:
        missing_rows = torch.cat([rows for relation, rows in partitions.items() if relation not in routes])
        missing_rows = missing_rows.sort().values
        missing_directions = both_directions(missing_rows, num_triples)
        checkpoint = resolve_fallback(cfg, model, adapter, state, valid, filtered, args, expert_dir)
        LOGGER.info("TEST fallback %s", checkpoint)
        install_expert(adapter, checkpoint, None, state)
        scores = evaluate_valid(cfg, model, restrict_targets(data, missing_rows), filtered)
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
    parser.add_argument("--dataset", choices=INGRAM_FAMILIES, default="NLIngram")
    parser.add_argument("--version", default="0")
    parser.add_argument("--checkpoint", "--ckpt", type=Path, help="Override the base checkpoint")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=2.)
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--eval-run", type=Path, help="Evaluate an existing expert run without training")
    parser.add_argument("--fallback-run", type=Path, help="TRIX run containing adapters/single-lora.pth")
    parser.add_argument("--data-root", type=Path, help="Root of the InGram dataset cache")
    parser.add_argument("--batch-size", type=int, help="Evaluation batch size; default: 32 for a fresh run")
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--grouping", choices=("embedding",), default="embedding")
    parser.add_argument("--embedding-anchors", type=int, default=8, help="Maximum distinct MSG heads per relation")
    parser.add_argument("--generations", type=int, default=75)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--linear-sigma", type=float, default=.03)
    parser.add_argument("--embedding-sigma", type=float, default=.1)
    parser.add_argument("--layernorm-sigma", type=float, default=.03)
    parser.add_argument("--eval-test", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if min(args.rank, args.num_experts, args.generations, args.seed) < 1 or args.population_size < 2:
        parser.error("rank, num-experts, generations and seed must be positive and population-size at least 2")
    if args.embedding_anchors < 1:
        parser.error("embedding-anchors must be positive")
    scales = (args.alpha, args.linear_sigma, args.embedding_sigma, args.layernorm_sigma)
    if any(not math.isfinite(value) or value <= 0 for value in scales):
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
        if cfg.model["class"] != "TRIX" or "entity_model_2" not in cfg.model:
            raise ValueError("A saved TRIX entity-prediction run is required")
        settings = SimpleNamespace(**saved["arguments"])
        settings.checkpoint = (args.checkpoint or Path(saved["checkpoint"])).expanduser().resolve()
        saved_root = cfg.dataset.root
    else:
        args.checkpoint = (args.checkpoint or DEFAULT_CHECKPOINT).expanduser().resolve()
        cfg = experiment_config(args)
    cfg.checkpoint = str(settings.checkpoint)
    cfg.dataset.root = str(resolve_data_root(cfg, args.data_root, saved_root))
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    device = torch.device(args.device) if args.device is not None else util.get_device(cfg)
    torch.manual_seed(settings.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    valid, test, filtered, names = prepare_data(cfg, device)
    partitions = relation_rows(valid)
    if expert_dir is None and not 1 <= args.num_experts <= len(partitions):
        raise ValueError(f"num-experts must be between 1 and the {len(partitions)} VALID relations")

    output = args.save_path.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output path must be a new or empty directory: {output}")
    adapters = output / "adapters"
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "log.txt")])
    LOGGER.info("Data root: %s", cfg.dataset.root)
    LOGGER.info("Base checkpoint: %s", settings.checkpoint)
    model, adapter, state = initialize_adapter(cfg, device, settings)
    run_arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if expert_dir is not None:
        run_arguments.update(dataset=cfg.dataset["class"], version=str(cfg.dataset.version),
                             checkpoint=str(settings.checkpoint))
    write_json(output / "run.json", {
        "arguments": run_arguments,
        "config": cfg, "checkpoint": state["base_checkpoint"],
        "checkpoint_sha256": state["base_checkpoint_sha256"], "fitness": "log-discount", "objective": "mrr",
    })
    if expert_dir is not None:
        routing = read_json(expert_dir / "routing.json")
        result = evaluate_test(
            cfg, model, adapter, state, valid, test, filtered, routing, expert_dir, args,
        )
        result.update(expert_run=str(expert_dir), num_experts=len(routing["expert_checkpoints"]),
                      routing_file=str(expert_dir / "routing.json"))
        write_json(output / "results.json", result)
        LOGGER.info("TEST expert-routed %s", result["routed_test_metrics"])
        LOGGER.info("Finished: %s", output)
        return

    adapters.mkdir()
    LOGGER.info("Dataset %s-%s, %d VALID relations, %d experts, %s grouping",
                args.dataset, args.version, len(partitions), args.num_experts, args.grouping)
    baseline = evaluate_valid(cfg, model, valid, filtered)
    started = perf_counter()
    routes, centers = fit_embedding_groups(model, valid, list(partitions), args)
    grouping_seconds = perf_counter() - started
    groups = grouped_rows(partitions, routes, args.num_experts)
    routing = {
        "relation_to_expert": routes, "relation_names": {relation: names.get(relation) for relation in routes},
        "expert_checkpoints": {group: f"adapters/expert-{group}.pth" for group in groups},
        "fallback": "single_lora",
    }
    routing["embedding_centers"] = centers
    routing["embedding_anchors"] = args.embedding_anchors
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
            cfg, model, adapter, state, restrict_targets(valid, rows), filtered,
            group, members, args, adapters,
        )
        reports[group]["checkpoint"] = str(checkpoint.relative_to(output))
        scatter_group(ranks, baseline, scores, rows, valid.target_edge_type.numel())

    routed = ValidationScores(ranks, baseline.negatives)
    result = {
        "num_experts": args.num_experts, "grouping": args.grouping,
        "grouping_seconds": grouping_seconds, "training_seconds": perf_counter() - started,
        "baseline_valid_metrics": all_metrics(cfg, baseline), "routed_valid_metrics": all_metrics(cfg, routed),
        "experts": reports, "routing_file": routing_path.name,
    }
    if args.eval_test:
        result.update(evaluate_test(
            cfg, model, adapter, state, valid, test, filtered, read_json(routing_path), output, args,
        ))
        LOGGER.info("TEST pretrained %s", result["baseline_test_metrics"])
        LOGGER.info("TEST expert-routed %s", result["routed_test_metrics"])
    write_json(output / "results.json", result)
    LOGGER.info("Finished: %s", output)


if __name__ == "__main__":
    main()
