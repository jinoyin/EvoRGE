"""Evolve KG-ICL-6L source checkpoint weights with Genome Update A/B."""

import argparse
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import pickle
import random
import re
from time import perf_counter
from types import SimpleNamespace
import zipfile
import sys

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[4] / "backbones" / "kgicl" / "src"))

from data_loader import DataLoader
from encoder.EntityEncoder import EntityEncoder
from metrics import cal_ranks, metric_values
from protocol import DEFAULT_DATA_ROOT, PROJECT_ROOT, PROTOCOL_VERSION

DEFAULT_POOL = Path(__file__).resolve().parents[3] / "source_models" / "kgicl"
LOGGER = logging.getLogger("genome_update_ab")
INDUCTIVE = (
    "WN18RR_v1_ind", "WN18RR_v2_ind", "WN18RR_v3_ind", "WN18RR_v4_ind",
    "fb237_v1_ind", "fb237_v2_ind", "fb237_v3_ind", "fb237_v4_ind",
    "nell_v1_ind", "nell_v2_ind", "nell_v3_ind", "nell_v4_ind", "ILPC-large", "ILPC-small",
)
FULLY_INDUCTIVE = (
    "FB-25", "FB-50", "FB-75", "FB-100", "NL-0", "NL-25", "NL-50", "NL-75", "NL-100",
    "WK-25", "WK-50", "WK-75", "WK-100",
)
TRANSDUCTIVE = (
    "WN18RR", "NELL-995", "FB15K-237-10", "FB15K-237-20", "FB15K-237-50",
    "ConceptNet", "codex-s", "WD-singer", "NELL23K",
)


# The legacy pool contains pickled Individual objects. Reconstruct their data
# records and tensors without importing their model or optimizer classes.
class LegacyRecord:
    def __init__(self, *args, **kwargs):
        pass


LEGACY_RECORDS = {
    ("argparse", "Namespace"),
    ("genome.individual", "Individual"),
    ("encoder.EntityEncoder", "EntityEncoder"),
    ("encoder.EntityEncoder", "GNNLayer"),
    ("encoder.PromptEncoder", "PromptEncoder"),
    ("encoder.nbfnet_layers", "GeneralizedRelationalConv"),
    ("inspect", "Parameter"),
    ("inspect", "_ParameterKind"),
    ("inspect", "_empty"),
    ("torch.nn.modules.activation", "RReLU"),
    ("torch.nn.modules.activation", "ReLU"),
    ("torch.nn.modules.container", "ModuleList"),
    ("torch.nn.modules.container", "Sequential"),
    ("torch.nn.modules.dropout", "Dropout"),
    ("torch.nn.modules.linear", "Linear"),
    ("torch.nn.modules.normalization", "LayerNorm"),
    ("torch.nn.modules.rnn", "GRU"),
    ("torch.nn.modules.sparse", "Embedding"),
    ("torch.optim.adam", "Adam"),
    ("torch.optim.lr_scheduler", "ExponentialLR"),
    ("torch_geometric.nn.aggr.basic", "SumAggregation"),
    ("torch_geometric.nn.conv.utils.inspector", "Inspector"),
}


class LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in LEGACY_RECORDS:
            return LegacyRecord
        if (module, name) in {("logging", "getLogger"), ("torch.nn.functional", "relu")}:
            return LegacyRecord
        if module in {"builtins", "__builtin__"} and name in {"dict", "set"}:
            return {"dict": dict, "set": set}[name]
        if module == "collections" and name in {"OrderedDict", "defaultdict"}:
            return {"OrderedDict": OrderedDict, "defaultdict": defaultdict}[name]
        if module == "torch._utils" and name in {"_rebuild_tensor_v2", "_rebuild_parameter"}:
            return getattr(torch._utils, name)
        raise pickle.UnpicklingError(f"Unsupported legacy checkpoint global {module}.{name}")


def legacy_state(module, prefix=""):
    state = {}
    for name, value in module._parameters.items():
        if value is not None:
            state[prefix + name] = value.detach()
    for name, value in module._buffers.items():
        if value is not None and name not in module._non_persistent_buffers_set:
            state[prefix + name] = value.detach()
    for name, child in module._modules.items():
        if child is not None:
            state.update(legacy_state(child, prefix + name + "."))
    return state


def load_weights(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        if not zipfile.is_zipfile(path):
            raise
        records = SimpleNamespace(__name__="legacy_weights", Unpickler=LegacyUnpickler)
        checkpoint = torch.load(path, map_location="cpu", pickle_module=records)
        if not isinstance(checkpoint, LegacyRecord) or not isinstance(getattr(checkpoint, "model", None), LegacyRecord):
            raise ValueError(f"Expected a legacy Individual model: {path}")
        return legacy_state(checkpoint.model)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected a state_dict checkpoint: {path}")
    return checkpoint.get("state_dict", checkpoint)


def selected_sources(args, rng):
    paths = {}
    pattern = re.compile(r"_data_(.+)_dim_32_layer_6_rel_layer_3__")
    for path in sorted(args.population_dir.glob("*/model_best.tar")):
        match = pattern.fullmatch(path.parent.name)
        if match:
            paths[match[1]] = path
    if not paths:
        raise ValueError(f"No 6L pool checkpoints found under {args.population_dir}")

    groups = {
        "inductive": INDUCTIVE,
        "fully_inductive": FULLY_INDUCTIVE,
        "transductive": TRANSDUCTIVE,
        "all": INDUCTIVE + TRANSDUCTIVE,
        "pool": tuple(paths),
    }
    names = [name for name in groups[args.kgtype] if name != args.dataset]
    missing = [name for name in names if name not in paths]
    if missing:
        raise FileNotFoundError(f"Missing source models in {args.population_dir}: {', '.join(missing)}")
    rng.shuffle(names)
    names = names[:min(args.population_size, args.source_count)]
    if not names:
        raise ValueError("No source models remain after excluding the target graph")
    return [(name, paths[name]) for name in names]


def load_population_state(path, schema):
    state = load_weights(path)
    if not isinstance(state, dict) or not state or not all(
        isinstance(name, str) and isinstance(tensor, torch.Tensor) for name, tensor in state.items()
    ):
        raise ValueError(f"Invalid model tensors in {path}")
    actual = {name: (tensor.shape, tensor.dtype) for name, tensor in state.items()}
    if schema is not None and actual != schema:
        raise ValueError(f"Model tensor layout differs across source checkpoints: {path}")
    return state, actual


def load_for_inference(model, state):
    if not model.args.use_rspmm:
        active = set(model.state_dict())
        # Released GPU checkpoints contain optional inactive RSPMM modules.
        state = {name: tensor for name, tensor in state.items()
                 if name in active or not (name.startswith("gnn_layers.") and ".conv." in name)}
    model.load_state_dict(state, strict=True)


def native_args(args, device):
    return SimpleNamespace(
        device=device, use_rspmm=args.use_rspmm, n_layer=6, n_relation_encoder_layer=3,
        hidden_dim=32, attn_dim=5, MSG="concat", act="idd", dropout=0.0,
        use_prompt_graph=True, use_token_set=True, shot=args.shot, path_hop=3,
        use_attn=True, attn_type="Sigmoid", AGG="max", AGG_rel="max",
        use_augment=False, relation_mask_rate=0.0, finetune=False,
        eval_direction=args.eval_direction, train_batch_size=args.batch_size, test_batch_size=args.batch_size,
    )


@torch.no_grad()
def evaluate_once(model, loader, order):
    ranks, negatives = [], []
    size = loader.kg.test_batch_size
    for start in range(0, len(order), size):
        ids = order[start:start + size]
        heads, rels, labels = loader.get_batch(ids, mode="test")
        scores = model(heads, rels, loader=loader, training=False)[0].cpu().numpy()
        filters = np.zeros_like(labels, dtype=bool)
        for row, (head, relation) in enumerate(zip(heads, rels, strict=True)):
            filters[row, loader.kg.filter[head, relation]] = True
        batch_ranks, batch_negatives = cal_ranks(scores, labels, filters, return_num_negative=True)
        ranks.append(batch_ranks)
        negatives.append(batch_negatives)
    ranks = np.concatenate(ranks)
    result = metric_values(ranks, np.concatenate(negatives))
    result.update({f"hits@{k}": float((ranks <= k).mean()) for k in (50, 100)})
    return result


def evaluate(model, loader, orders):
    while True:
        try:
            measurements = [evaluate_once(model, loader, order) for order in orders]
            return {key: float(np.mean([scores[key] for scores in measurements])) for key in measurements[0]}
        except torch.cuda.OutOfMemoryError:
            if loader.kg.test_batch_size <= 1:
                raise
        loader.kg.test_batch_size //= 2
        torch.cuda.empty_cache()
        LOGGER.info("Reduced %s batch size to %d after CUDA OOM", loader.name, loader.kg.test_batch_size)


@dataclass
class Individual:
    identifier: str
    weights: dict[str, torch.Tensor]
    valid_metrics: dict[str, float]


def better(candidate, champion, flag):
    if champion is None:
        return True
    mrr, hit = candidate.valid_metrics["mrr"], candidate.valid_metrics["hits@1"]
    best_mrr, best_hit = champion.valid_metrics["mrr"], champion.valid_metrics["hits@1"]
    if flag == 1:
        return mrr > best_mrr
    if flag == 2:
        return hit > best_hit
    if flag == 3:
        return mrr > best_mrr and hit > best_hit
    if flag == 4:
        return mrr + hit > best_mrr + best_hit
    return mrr * hit > best_mrr * best_hit


def breed(elite, parent, args, rng, tensor_rng):
    coefficient = rng.uniform(-args.crossover_beta, 1 + args.crossover_beta)
    mutate = rng.random() < args.individual_mutation_rate
    child = {}
    for name, best in elite.weights.items():
        other = parent.weights[name]
        if not best.is_floating_point():
            child[name] = best.clone()
            continue
        tensor = coefficient * best + (1 - coefficient) * other
        if mutate:
            mask = torch.rand(best.shape, generator=tensor_rng) < args.gene_mutation_rate
            noise = torch.randn(best.shape, dtype=best.dtype, generator=tensor_rng) * args.sigma
            marked_delta = noise + args.lambda_dir * (best - other)
            tensor.add_(marked_delta * mask)
        child[name] = tensor
    return child, coefficient, mutate


def save_best(path, individual, args):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "state_dict": individual.weights,
        "best_valid_metrics": individual.valid_metrics,
        "best_individual": individual.identifier,
        "metadata": {
            "evaluation_protocol": PROTOCOL_VERSION, "pretraining_protocol": "legacy/unverified",
            "method": "genome-update-ab", "population_dir": str(args.population_dir),
            "target_dataset": args.dataset, "selection_flag": args.flag,
        },
    }, temporary)
    temporary.replace(path)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def evolve(args, model, valid, sources, output, rng):
    tensor_rng = torch.Generator().manual_seed(args.seed)
    orders_rng = np.random.default_rng(args.seed)
    orders = [orders_rng.permutation(len(valid.kg.query)) for _ in range(args.eval_repeats)]
    population, champion, schema = [], None, None
    evaluated = 0

    with (output / "history.jsonl").open("w", encoding="utf-8") as history:
        def assess(identifier, weights, turn, **details):
            nonlocal champion, evaluated
            load_for_inference(model, weights)
            candidate = Individual(identifier, weights, evaluate(model, valid, orders))
            improved = better(candidate, champion, args.flag)
            if improved:
                champion = candidate
                save_best(output / "model_best.tar", champion, args)
            evaluated += 1
            history.write(json.dumps({
                "turn": turn, "individual": identifier, "valid_metrics": candidate.valid_metrics,
                "new_best": improved, "batch_size": valid.kg.test_batch_size, **details,
            }) + "\n")
            history.flush()
            LOGGER.info("Turn %d | %s | VALID MRR %.6f | Hits@1 %.6f%s",
                        turn, identifier, candidate.valid_metrics["mrr"],
                        candidate.valid_metrics["hits@1"], " | new best" if improved else "")
            return candidate

        for source, path in sources:
            weights, schema = load_population_state(path, schema)
            population.append(assess(f"source:{source}", weights, 0, checkpoint=str(path)))

        for turn in range(1, args.turns + 1):
            children = []
            for index, parent in enumerate(population, start=1):
                elite = champion
                weights, coefficient, mutated = breed(elite, parent, args, rng, tensor_rng)
                children.append(assess(
                    f"turn-{turn:02d}-child-{index:02d}", weights, turn,
                    parents=[elite.identifier, parent.identifier], elite_coefficient=coefficient, mutated=mutated,
                ))
            population.extend(children)
            rng.shuffle(population)
            if len(population) > args.population_size:
                population.sort(key=lambda candidate: candidate.valid_metrics["mrr"], reverse=True)
                population = population[:args.population_size]
    return champion, evaluated


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="NL-0", help="Target KG with aligned VALID and TEST splits")
    parser.add_argument("--population-dir", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--kgtype", choices=("all", "inductive", "fully_inductive", "transductive", "pool"), default="all")
    parser.add_argument("--source-count", "--sourceKGnumber", type=int, default=23)
    parser.add_argument("--population-size", "--population_size", type=int, default=50)
    parser.add_argument("--turns", "--turn", type=int, default=3)
    parser.add_argument("--eval-repeats", type=int, default=3)
    parser.add_argument("--flag", type=int, choices=range(1, 6), default=1,
                        help="Select by MRR, Hits@1, both improving, arithmetic mean, or geometric mean")
    parser.add_argument("--gene-mutation-rate", "--gene_mutation_rate", type=float, default=.01)
    parser.add_argument("--individual-mutation-rate", "--individual_mutation_rate", type=float, default=.5)
    parser.add_argument("--crossover-beta", "--crossover_beta", type=float, default=.1)
    parser.add_argument("--lambda-dir", "--lambda_dir", type=float, default=.001)
    parser.add_argument("--sigma", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--batch-size", "--test_batch_size", type=int, default=512)
    parser.add_argument("--eval-direction", choices=("both", "tail", "auto"), default="both")
    parser.add_argument("--device", help="Override the default CUDA or CPU device")
    parser.add_argument("--use-rspmm", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the KG-ICL GPU backend on CUDA")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.dataset):
        parser.error("dataset must be a single cache directory name")
    if min(args.source_count, args.population_size, args.eval_repeats, args.batch_size, args.shot) < 1:
        parser.error("source-count, population-size, eval-repeats, batch-size and shot must be positive")
    if args.turns < 0 or not 0 <= args.seed < 2**32:
        parser.error("turns must be nonnegative and seed must be in [0, 2**32)")
    if not all(0 <= p <= 1 for p in (args.gene_mutation_rate, args.individual_mutation_rate)):
        parser.error("mutation rates must be between 0 and 1")
    if not all(math.isfinite(x) and x >= 0 for x in (args.crossover_beta, args.lambda_dir, args.sigma)):
        parser.error("crossover-beta, lambda-dir and sigma must be finite and nonnegative")
    return args


def main():
    args = parse_args()
    args.population_dir = args.population_dir.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    args.save_path = args.save_path.expanduser().resolve()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if args.use_rspmm is None:
        args.use_rspmm = device.type == "cuda"
    if args.use_rspmm and device.type != "cuda":
        raise ValueError("RSPMM requires CUDA; use --no-use-rspmm for CPU")
    paths = {split: args.data_root / args.dataset / split for split in ("valid", "test")}
    for path in paths.values():
        if not (path / "protocol.json").is_file():
            raise FileNotFoundError(f"Aligned target data missing: {path}; prepare the dataset or set --data-root")

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sources = selected_sources(args, rng)
    output = args.save_path
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output path must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "log.txt")])
    LOGGER.info("Target %s | %s | population: %d sources, capacity %d | %d turns",
                args.dataset, device, len(sources), args.population_size, args.turns)

    native = native_args(args, device)
    valid = DataLoader(native, str(paths["valid"]), args.dataset)
    if not valid.kg.query:
        raise ValueError("VALID has no queries")
    model = EntityEncoder(native).to(device).eval()
    write_json(output / "run.json", {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device": str(device), "evaluation_protocol": PROTOCOL_VERSION,
        "valid_query_sha256": valid.kg.protocol["query_sha256"],
        "source_checkpoints": {name: str(path) for name, path in sources},
    })
    started = perf_counter()
    champion, evaluated = evolve(args, model, valid, sources, output, rng)
    evolution_seconds = perf_counter() - started

    # TEST is loaded and scored once, after VALID has selected the checkpoint.
    test = DataLoader(native, str(paths["test"]), args.dataset)
    if not test.kg.query:
        raise ValueError("TEST has no queries")
    load_for_inference(model, champion.weights)
    test_metrics = evaluate(model, test, [np.arange(len(test.kg.query))])
    write_json(output / "results.json", {
        "dataset": args.dataset, "best_individual": champion.identifier,
        "best_valid_metrics": champion.valid_metrics, "test_metrics": test_metrics,
        "evaluated_individuals": evaluated, "evolution_seconds": evolution_seconds,
        "valid_batch_size": valid.kg.test_batch_size, "test_batch_size": test.kg.test_batch_size,
        "test_query_sha256": test.kg.protocol["query_sha256"],
        "checkpoint": str(output / "model_best.tar"),
    })
    LOGGER.info("%s selected on VALID with MRR %.6f | TEST MRR %.6f | %s",
                champion.identifier, champion.valid_metrics["mrr"], test_metrics["mrr"], output)


if __name__ == "__main__":
    main()
