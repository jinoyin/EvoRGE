"""Train relation-group LoRA experts with KG-ICL-6L entity prediction."""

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
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoint" / "KG-ICL-6L" / "model_best.tar"
DEFAULT_BATCH_SIZE = 64
LOGGER = logging.getLogger("relation_group_experts")

sys.path.insert(0, str(ROOT / "src"))

from data_loader import DataLoader
from encoder.EntityEncoder import EntityEncoder
from metrics import cal_ranks, metric_values
from protocol import DEFAULT_DATA_ROOT, PROTOCOL_VERSION


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def setup(args):
    expert_dir = args.eval_run.expanduser().resolve() if args.eval_run else None
    settings = copy.copy(args)
    if expert_dir is not None:
        meta = read_json(expert_dir / "run.json")
        if meta["model"] != "KG-ICL-6L":
            raise ValueError("A saved KG-ICL-6L entity-prediction run is required")
        settings = SimpleNamespace(**meta["arguments"])
        settings.checkpoint = args.checkpoint or Path(meta["checkpoint"])
        settings.data_root = args.data_root or Path(settings.data_root)
        if args.batch_size is not None:
            settings.batch_size = args.batch_size
        if args.use_rspmm is not None:
            settings.use_rspmm = args.use_rspmm

    settings.checkpoint = (settings.checkpoint or DEFAULT_CHECKPOINT).expanduser().resolve()
    settings.data_root = (settings.data_root or DEFAULT_DATA_ROOT).expanduser().resolve()
    settings.batch_size = settings.batch_size or DEFAULT_BATCH_SIZE
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if settings.use_rspmm is None:
        settings.use_rspmm = device.type == "cuda"
    if settings.use_rspmm and device.type != "cuda":
        raise ValueError("RSPMM requires CUDA; use --no-use-rspmm for CPU")
    return settings, device, expert_dir


def load_model(settings, device):
    native = SimpleNamespace(
        device=device, use_rspmm=settings.use_rspmm, n_layer=6, n_relation_encoder_layer=3,
        hidden_dim=32, attn_dim=5, MSG="concat", act="idd", dropout=0.0,
        use_prompt_graph=True, use_token_set=True, shot=settings.shot, path_hop=3,
        use_attn=True, attn_type="Sigmoid", AGG="max", AGG_rel="max",
        use_augment=False, relation_mask_rate=0.0, finetune=False,
        eval_direction="both", train_batch_size=settings.batch_size, test_batch_size=settings.batch_size,
    )
    model = EntityEncoder(native)
    checkpoint = torch.load(settings.checkpoint, map_location="cpu", weights_only=True)
    state_dict = checkpoint["state_dict"]
    if not settings.use_rspmm:
        expected = set(model.state_dict())
        # Same inactive RSPMM checkpoint keys as Experiment.load_checkpoint.
        state_dict = {
            key: value for key, value in state_dict.items()
            if key in expected or not (key.startswith("gnn_layers.") and ".conv." in key)
        }
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    provenance = checkpoint.get("metadata", {}).get("pretraining_protocol", "legacy/unverified")
    return model, native, provenance


def load_splits(settings, native):
    if settings.dataset == "LocalIngram":
        label = settings.version
    else:
        label = f"{settings.dataset.removesuffix('Ingram')}-{settings.version}"
    directory = settings.data_root / label
    valid, test = (DataLoader(native, str(directory / split), label) for split in ("valid", "test"))
    for loader, split in ((valid, "valid"), (test, "test")):
        meta = loader.kg.protocol
        if meta["dataset"] != label or meta["part"] != split or meta["background_sources"] != ["inference"]:
            raise ValueError(f"{label}/{split} does not use the original inference message graph")
        if len(loader.kg.data) == 0:
            raise ValueError(f"{label}/{split} has no queries")
    if (valid.kg.entity2id != test.kg.entity2id or valid.kg.relation2id != test.kg.relation2id
            or not np.array_equal(valid.kg.background, test.kg.background)):
        raise ValueError("VALID and TEST must use the same entity/relation IDs and MSG graph")
    return valid, test


def relation_rows(loader):
    offset = loader.kg.relation_num // 2
    relations = loader.kg.data[:, 1] % offset
    return {int(relation): np.flatnonzero(relations == relation) for relation in np.unique(relations)}


def grouped_rows(partitions, routes):
    chunks = {}
    for relation, rows in partitions.items():
        if relation in routes:
            chunks.setdefault(routes[relation], []).append(rows)
    return {group: np.sort(np.concatenate(chunks[group])) for group in sorted(chunks)}


@dataclass
class Ranking:
    ranks: np.ndarray
    negatives: np.ndarray


@torch.no_grad()
def evaluate(model, loader, rows=None):
    """Filtered entity ranks in the native split order, including both directions."""
    if rows is None:
        rows = np.arange(len(loader.kg.data))
    count = loader.kg.test_batch_size
    ranks, negatives = [], []
    numpy_state = np.random.get_state()
    try:
        for start in range(0, len(rows), count):
            batch = rows[start:start + count]
            subjects, relations, labels = loader.get_batch(batch, mode="test")
            scores = model(subjects, relations, loader=loader, training=False)[0].cpu().numpy()
            filters = np.zeros_like(labels, dtype=bool)
            for row, (head, relation) in enumerate(zip(subjects, relations, strict=True)):
                filters[row, loader.kg.filter[(head, relation)]] = True
            r, n = cal_ranks(scores, labels, filters, return_num_negative=True)
            ranks.append(r)
            negatives.append(n)
    finally:
        # KG-ICL consumes NumPy draws even with relation augmentation disabled.
        np.random.set_state(numpy_state)
    return Ranking(np.concatenate(ranks), np.concatenate(negatives))


def log_discount(ranks):
    return 1.0 / np.log2(ranks + 1)


def metrics(scores):
    return {**metric_values(scores.ranks, scores.negatives),
            "log-discount": float(log_discount(scores.ranks).mean())}


def scatter_ranks(ranks, baseline, scores, rows):
    if not np.array_equal(scores.negatives, baseline.negatives[rows]):
        raise RuntimeError("Filtered candidate counts changed on the selected queries")
    ranks[rows] = scores.ranks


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
        rows = weight.shape[0]
        columns = weight.numel() // rows
        self.scale = alpha / rank
        self.A = nn.Parameter(weight.new_empty(rank, columns), requires_grad=False)
        self.B = nn.Parameter(weight.new_zeros(rows, rank), requires_grad=False)
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, original):
        return original + (self.scale * (self.B @ self.A)).reshape(self.shape)


class ExpertLoRA:
    """Keep the original Linear, Embedding and LayerNorm factor order."""

    def __init__(self, model, rank, alpha, linear_sigma, embedding_sigma, layernorm_sigma):
        # The native entity forward never invokes these query heads or RSPMM's
        # placeholder projections. Exclude them from both backend adapter layouts.
        inactive = ("layer_norms_query.", "query_transfer.", "W_score.")
        modules = [(path, module) for path, module in model.named_modules()
                   if not path.startswith(inactive) and ".conv." not in path]
        embeddings = [(path, module) for path, module in modules if isinstance(module, nn.Embedding)]
        model.requires_grad_(False)
        self.layers = {}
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
        for path, module in embeddings:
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


@torch.no_grad()
def relation_embeddings(model, loader, relation_ids):
    """Pool each directed prompt encoding across the same shots used for inference."""
    model.eval()
    offset = loader.kg.relation_num // 2
    ids = np.asarray(relation_ids, dtype=np.int64)
    embeddings = []
    for start in range(0, len(ids), 32):
        direct = ids[start:start + 32]
        queries = np.concatenate((direct, direct + offset))
        repeated = np.repeat(queries, model.args.shot)
        graph = loader.get_case_graph(repeated, False)
        features, _, _ = model.relation_encoder(*graph, loader, shot=model.args.shot)
        rows = torch.arange(len(queries), device=features.device)
        query_ids = torch.as_tensor(queries, device=features.device)
        forward, inverse = features[rows, query_ids].chunk(2)
        embeddings.append(F.normalize(torch.cat((forward, inverse), dim=1), dim=1).double().cpu().numpy())
    return np.concatenate(embeddings)


def nearest_experts(embeddings, centers):
    return np.square(embeddings[:, None, :] - centers[None, :, :]).sum(axis=2).argmin(axis=1).tolist()


def fit_embedding_groups(model, valid, relation_ids, args):
    experts = args.num_experts
    from sklearn.cluster import KMeans

    features = relation_embeddings(model, valid, relation_ids)
    centers = KMeans(n_clusters=experts, n_init=10, random_state=args.seed).fit(features).cluster_centers_
    labels = nearest_experts(features, centers)
    if len(set(labels)) != experts:
        raise ValueError("Relation embeddings did not produce the requested number of nonempty experts")
    return dict(zip(relation_ids, labels, strict=True)), centers.tolist()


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


def train_group(model, adapter, state, valid, rows, group, members, args, output):
    adapter.set_vector(np.zeros(adapter.dimension))
    latest = initial = selected = None
    best_generation = 0

    def score_candidate():
        nonlocal latest
        latest = evaluate(model, valid, rows)
        return float((1.0 / latest.ranks).mean()), float(log_discount(latest.ranks).mean())

    def on_best(generation):
        nonlocal initial, selected, best_generation
        if generation == 0:
            initial = latest
        selected, best_generation = latest, generation

    name = f"expert-{group}" if group is not None else "single-lora"
    with (output / f"{name}.jsonl").open("w", encoding="utf-8") as history:
        def record(row):
            history.write(json.dumps(row) + "\n")
            history.flush()

        best, stop = search(
            adapter, score_candidate, args.generations, args.population_size, args.seed, on_best, record,
        )

    checkpoint = output / f"{name}.pth"
    torch.save({
        **state, "adapter": adapter.adapter_state(), "expert_id": group, "relation_ids": members,
        "objective": "mrr", "fitness": "log-discount", "generation": best_generation, "valid_mrr": best,
    }, checkpoint)
    report = {
        "relation_ids": members, "valid_triples": len(rows) // 2,
        "generations_completed": args.generations, "best_generation": best_generation,
        "baseline_valid_metrics": metrics(initial), "selected_valid_metrics": metrics(selected), "stop": stop,
    }
    return checkpoint, selected, report


@torch.no_grad()
def install_expert(adapter, checkpoint, expert_id, state):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if any(saved.get(key) != state[key] for key in ("base_checkpoint_sha256", "dataset", "shot")):
        raise ValueError(f"Adapter uses a different base checkpoint, dataset or shot count: {checkpoint}")
    if saved["expert_id"] != expert_id or set(saved["adapter"]) != set(adapter.layers):
        raise ValueError(f"Checkpoint does not match expert {expert_id}: {checkpoint}")
    for name, layer in adapter.layers.items():
        factors = saved["adapter"][name]
        if factors["scale"] != layer.scale or factors["A"].shape != layer.A.shape or factors["B"].shape != layer.B.shape:
            raise ValueError(f"Adapter shape or scale mismatch for {name}: {checkpoint}")
        layer.A.copy_(factors["A"])
        layer.B.copy_(factors["B"])


def resolve_fallback(model, adapter, state, valid, args, expert_dir):
    fallback_dir = args.fallback_run.expanduser().resolve() if args.fallback_run else expert_dir
    checkpoint = fallback_dir / "adapters" / "single-lora.pth"
    if checkpoint.is_file():
        return checkpoint
    if args.eval_run is not None or args.fallback_run is not None:
        raise FileNotFoundError(f"Expected a KG-ICL single-LoRA adapter at {checkpoint}")

    LOGGER.info("Training one KG-ICL LoRA on all VALID queries for unmatched TEST relations")
    checkpoint, _, report = train_group(
        model, adapter, state, valid, np.arange(len(valid.kg.data)), None, list(relation_rows(valid)),
        args, expert_dir / "adapters",
    )
    write_json(expert_dir / "single_lora.json", report)
    return checkpoint


def evaluate_test(model, adapter, state, valid, test, routing, expert_dir, args):
    valid_routes = {int(relation): group for relation, group in routing["relation_to_expert"].items()}
    checkpoints = routing["expert_checkpoints"]
    pretrained_fallback = routing.get("fallback") == "pretrained" and args.fallback_run is None
    partitions = relation_rows(test)
    adapter.set_vector(np.zeros(adapter.dimension))
    centers = routing.get("embedding_centers")
    routes = valid_routes
    saved_test_routes = routing.get("test_relation_to_expert")
    if saved_test_routes is not None:
        routes = {int(relation): group for relation, group in saved_test_routes.items()}
    elif centers is not None:
        msg_relations = set(test.kg.background[:, 1].tolist())
        supported = [relation for relation in partitions if relation in msg_relations]
        routes = {}
        if supported:
            labels = nearest_experts(relation_embeddings(model, test, supported), np.asarray(centers))
            routes = dict(zip(supported, labels, strict=True))

    groups = grouped_rows(partitions, routes)
    baseline = evaluate(model, test)
    ranks = baseline.ranks.copy()
    for group, rows in groups.items():
        install_expert(adapter, expert_dir / checkpoints[str(group)], group, state)
        scores = evaluate(model, test, rows)
        scatter_ranks(ranks, baseline, scores, rows)

    routed = Ranking(ranks, baseline.negatives)
    covered = sum(len(rows) for rows in groups.values())
    result = {
        "baseline_test_metrics": metrics(baseline),
        "pretrained_fallback_test_metrics": metrics(routed),
        "test_expert_triples": covered // 2,
        "test_single_lora_triples": 0 if pretrained_fallback else (len(ranks) - covered) // 2,
        "test_pretrained_fallback_triples": (len(ranks) - covered) // 2 if pretrained_fallback else 0,
        "test_expert_triples_by_id": {group: len(rows) // 2 for group, rows in groups.items()},
    }
    if covered < len(ranks) and not pretrained_fallback:
        rows = np.sort(np.concatenate([rows for relation, rows in partitions.items() if relation not in routes]))
        checkpoint = resolve_fallback(model, adapter, state, valid, args, expert_dir)
        LOGGER.info("TEST fallback %s", checkpoint)
        install_expert(adapter, checkpoint, None, state)
        scores = evaluate(model, test, rows)
        scatter_ranks(ranks, baseline, scores, rows)
        result["fallback_checkpoint"] = str(checkpoint)
        result["fallback_subset_metrics"] = {
            "pretrained": metrics(Ranking(baseline.ranks[rows], baseline.negatives[rows])),
            "single_lora": metrics(scores),
        }
    result["routed_test_metrics"] = metrics(routed)
    if centers is not None:
        unseen = [relation for relation in partitions if relation not in valid_routes]
        result["test_relation_to_expert"] = routes
        result["test_unseen_relation_triples"] = sum(len(partitions[relation]) for relation in unseen) // 2
        result["test_unseen_expert_triples"] = sum(len(partitions[relation]) for relation in unseen if relation in routes) // 2
        if unseen:
            rows = np.concatenate([partitions[relation] for relation in unseen])
            result["test_unseen_relation_metrics"] = metrics(Ranking(ranks[rows], baseline.negatives[rows]))
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="NLIngram", metavar="FAMILY")
    parser.add_argument("--version", default="25")
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--checkpoint", "--ckpt", type=Path, help="Override checkpoint/KG-ICL-6L/model_best.tar")
    parser.add_argument("--data-root", type=Path, help="Root of KG-ICL aligned caches")
    parser.add_argument("--device", help="Override cuda:0 or cpu auto-detection")
    parser.add_argument("--use-rspmm", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the KG-ICL GPU backend by default on CUDA")
    parser.add_argument("--batch-size", type=int, help=f"Entity evaluation batch size; default: {DEFAULT_BATCH_SIZE}")
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--eval-run", type=Path, help="Evaluate an existing expert run without training")
    parser.add_argument("--fallback-run", type=Path, help="Run with a compatible adapters/single-lora.pth")
    parser.add_argument("--eval-test", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--grouping", choices=("embedding",), default="embedding")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--linear-sigma", type=float, default=.03)
    parser.add_argument("--embedding-sigma", type=float, default=.1)
    parser.add_argument("--layernorm-sigma", type=float, default=.03)
    parser.add_argument("--generations", type=int, default=75)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1024)
    args = parser.parse_args()
    if min(args.num_experts, args.rank, args.generations, args.seed, args.shot) < 1:
        parser.error("num-experts, rank, generations, seed and shot must be positive")
    if args.population_size < 2:
        parser.error("population-size must be at least 2")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size must be positive")
    scales = (args.alpha, args.linear_sigma, args.embedding_sigma, args.layernorm_sigma)
    if any(not math.isfinite(value) or value <= 0 for value in scales):
        parser.error("alpha and group sigmas must be finite and positive")
    if args.eval_run is not None and not args.eval_test:
        parser.error("--eval-run requires TEST evaluation")
    return args


def main():
    args = parse_args()
    settings, device, expert_dir = setup(args)
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output = args.save_path.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output path must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "log.txt")])
    LOGGER.info("Checkpoint: %s; data: %s; device: %s; batch: %d; shot: %d; RSPMM: %s",
                settings.checkpoint, settings.data_root, device, settings.batch_size, settings.shot, settings.use_rspmm)
    model, native, provenance = load_model(settings, device)
    valid, test = load_splits(settings, native)
    adapter = ExpertLoRA(model, settings.rank, settings.alpha, settings.linear_sigma,
                         settings.embedding_sigma, settings.layernorm_sigma)
    state = {
        "base_checkpoint": str(settings.checkpoint),
        "base_checkpoint_sha256": hashlib.sha256(settings.checkpoint.read_bytes()).hexdigest(),
        "dataset": valid.name, "shot": settings.shot, "rank": settings.rank, "alpha": settings.alpha,
    }
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(settings).items()}
    write_json(output / "run.json", {
        "model": "KG-ICL-6L", "arguments": arguments, "checkpoint": state["base_checkpoint"],
        "checkpoint_sha256": state["base_checkpoint_sha256"], "pretraining_protocol": provenance,
        "evaluation_protocol": PROTOCOL_VERSION, "backend": "rspmm" if settings.use_rspmm else "torch-scatter",
        "query_sha256": {split: loader.kg.protocol["query_sha256"] for split, loader in (("valid", valid), ("test", test))},
        "fitness": "log-discount", "objective": "mrr",
    })
    if expert_dir is not None:
        source = expert_dir / "routing.json"
        routing = read_json(source)
        result = evaluate_test(model, adapter, state, valid, test, routing, expert_dir, args)
        result.update(expert_run=str(expert_dir), num_experts=len(routing["expert_checkpoints"]), routing_file=str(source))
    else:
        partitions = relation_rows(valid)
        if not 1 <= args.num_experts <= len(partitions):
            raise ValueError(f"num-experts must be between 1 and the {len(partitions)} VALID relations")

        adapters = output / "adapters"
        adapters.mkdir()
        LOGGER.info("%s, %d VALID relations, %d experts, %s grouping, CMA dimension %d",
                    valid.name, len(partitions), args.num_experts, args.grouping, adapter.dimension)
        baseline = evaluate(model, valid)
        started = perf_counter()
        routes, centers = fit_embedding_groups(model, valid, list(partitions), args)
        grouping_seconds = perf_counter() - started
        groups = grouped_rows(partitions, routes)
        routing = {
            "relation_to_expert": routes,
            "relation_names": {relation: valid.kg.id2relation[relation] for relation in routes},
            "expert_checkpoints": {group: f"adapters/expert-{group}.pth" for group in groups},
            "fallback": "single_lora",
        }
        routing["embedding_centers"] = centers
        routing_path = output / "routing.json"
        write_json(routing_path, routing)

        ranks = baseline.ranks.copy()
        reports = {}
        started = perf_counter()
        for group, rows in groups.items():
            members = [relation for relation in routes if routes[relation] == group]
            LOGGER.info("Expert %d/%d: %d relations, %d VALID triples, %d generations",
                        group + 1, args.num_experts, len(members), len(rows) // 2, args.generations)
            checkpoint, scores, reports[group] = train_group(
                model, adapter, state, valid, rows, group, members, args, adapters,
            )
            reports[group]["checkpoint"] = str(checkpoint.relative_to(output))
            scatter_ranks(ranks, baseline, scores, rows)
        result = {
            "num_experts": args.num_experts, "grouping": args.grouping,
            "grouping_seconds": grouping_seconds, "training_seconds": perf_counter() - started,
            "baseline_valid_metrics": metrics(baseline),
            "routed_valid_metrics": metrics(Ranking(ranks, baseline.negatives)),
            "experts": reports, "routing_file": routing_path.name,
        }
        if args.eval_test:
            result.update(evaluate_test(model, adapter, state, valid, test, read_json(routing_path), output, args))
    write_json(output / "results.json", result)
    if "routed_test_metrics" in result:
        LOGGER.info("TEST expert-routed %s", result["routed_test_metrics"])
    LOGGER.info("Finished: %s", output)


if __name__ == "__main__":
    main()
