"""Evolve TRIX entity-prediction weights with the CMA-ES run_GA.py workflow."""

import argparse
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import random
import re
import sys

import torch
from torch_geometric.data import Data

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_POPULATION = PROJECT.parents[1] / "source_models" / "trix"
SOURCE_DATASETS = (
    "fb237_v3_ind", "FB15K-237-10", "nell_v1_ind", "nell_v2_ind", "FB15K-237-20",
    "NELL23K", "fb237_v1_ind", "fb237_v4_ind", "ILPC-small", "nell_v3_ind",
    "nell_v4_ind", "codex-s", "NELL-995", "fb237_v2_ind", "ILPC-large", "WD-singer",
    "ConceptNet", "WN18RR_v2_ind", "FB15K-237-50", "WN18RR_v3_ind", "WN18RR_v1_ind",
    "WN18RR_v4_ind", "WN18RR",
)
INFERENCE_FILES = ("transductive_train.txt", "inference_graph.txt", "inf_valid.txt", "inf_test.txt")

sys.path.insert(0, str(PROJECT / "src"))
from run_entity import test as evaluate
from trix import util
from trix.models_entity import TRIX


@dataclass
class Individual:
    weights: dict[str, torch.Tensor]
    mrr: float
    dataset: str


def source_checkpoint(pool, dataset):
    checkpoint = pool / dataset / "best_checkpoint.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def prepare_data(cfg, device):
    dataset = util.build_dataset(cfg)
    valid_data, test_data = dataset[1].to(device), dataset[2].to(device)
    if not (torch.equal(valid_data.edge_index, test_data.edge_index)
            and torch.equal(valid_data.edge_type, test_data.edge_type)):
        raise ValueError("Expected VALID and TEST to use the same InGram message graph")
    if not valid_data.target_edge_type.numel() or not test_data.target_edge_type.numel():
        raise ValueError("VALID and TEST must both have target triples")
    # Follow TRIX's native filtered-ranking protocol for InGram.
    filtered = Data(
        edge_index=torch.cat((valid_data.edge_index, valid_data.target_edge_index, test_data.target_edge_index), dim=1),
        edge_type=torch.cat((valid_data.edge_type, valid_data.target_edge_type, test_data.target_edge_type)),
        num_nodes=test_data.num_nodes,
    )
    return valid_data, test_data, filtered


def target_config(args, dataset_class, version, root):
    cfg = util.load_config(str(PROJECT / "config/run_entity_inductive.yaml"), {
        "dataset": dataset_class, "version": json.dumps(version), "gpus": "null",
        "epochs": 0, "bpe": "null", "ckpt": "null",
    })
    cfg.dataset.root = str(root)
    cfg.train.batch_size = args.batch_size
    return cfg


def prepare_target(args, device, logger):
    ingram = re.fullmatch(r"(NL|FB|WK)-([0-9]+)", args.dataset)
    if ingram:
        family, version = ingram.groups()
        dataset_class = f"{family}Ingram"
        layout = Path("ingram") / family.lower() / version / "raw"
    else:
        version = args.dataset
        dataset_class = "LocalIngram"
        layout = Path("ingram") / "local" / version / "raw"
    root = args.data_root.expanduser().resolve()
    raw = root / layout
    for name in INFERENCE_FILES:
        path = raw / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    logger.info("Dataset inputs: %s", raw)
    cfg = target_config(args, dataset_class, version, root)
    return cfg, prepare_data(cfg, device)


def breed(elite, parent, args, rng):
    coefficient = rng.uniform(-args.crossover_beta, 1 + args.crossover_beta)
    mutate = rng.random() < args.individual_mutation_rate
    child = {}
    for name, best in elite.weights.items():
        if not best.is_floating_point():
            child[name] = best.clone()
            continue
        other = parent.weights[name]
        tensor = coefficient * best + (1 - coefficient) * other
        if mutate:
            mask = torch.rand(best.shape, device=best.device) < args.gene_mutation_rate
            noise = torch.randn_like(best) * args.sigma + args.lambda_dir * (best - other)
            tensor.add_(noise * mask)
        child[name] = tensor
    return child


def save_best(individual, save_path):
    checkpoint = save_path / "model_best.tar"
    pending = checkpoint.with_suffix(".tmp")
    torch.save({
        "model": {name: tensor.cpu() for name, tensor in individual.weights.items()},
        "mrr": individual.mrr,
        "dataset": individual.dataset,
    }, pending)
    pending.replace(checkpoint)


def run_ga(args, cfg, model, data, device, sources, logger, rng):
    valid_data, test_data, filtered = data

    def assess(name, weights):
        model.load_state_dict(weights)
        scores = [
            evaluate(cfg, model, valid_data, device, logger, filtered_data=filtered).item()
            for _ in range(args.eval_repeats)
        ]
        mrr = sum(scores) / len(scores)
        if not math.isfinite(mrr):
            raise ValueError(f"Non-finite validation MRR for {name}")
        logger.info("%s VALID mean MRR: %.6f", name, mrr)
        return Individual(weights, mrr, name)

    population = []
    for dataset, checkpoint in sources:
        logger.info("Source %s: %s", dataset, checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        population.append(assess(dataset, {name: tensor.to(device) for name, tensor in state.items()}))
    best = max(population, key=lambda item: item.mrr)
    save_best(best, args.save_path)

    for turn in range(1, args.turns + 1):
        logger.info("Turn %d / %d", turn, args.turns)
        offspring = []
        for parent in population:
            name = f"{best.dataset}_{parent.dataset}"
            if len(name) > 64:
                name = f"{name[:25]}...{name[-36:]}"
            child = assess(name, breed(best, parent, args, rng))
            offspring.append(child)
            if child.mrr > best.mrr:
                best = child
                save_best(best, args.save_path)
                logger.info("New best: %s, VALID MRR %.6f", best.dataset, best.mrr)
        population.extend(offspring)
        rng.shuffle(population)
        if len(population) > args.population_size:
            population.sort(key=lambda item: item.mrr, reverse=True)
            del population[args.population_size:]
        logger.info("Turn %d finished: population %d, best MRR %.6f", turn, len(population), best.mrr)

    logger.info("Best on VALID: %s (mean MRR %.6f)", best.dataset, best.mrr)
    model.load_state_dict(best.weights)
    logger.info("Final evaluation on TEST")
    metrics = evaluate(cfg, model, test_data, device, logger, filtered_data=filtered, return_metrics=True)
    values = [args.dataset, *(f"{metrics[name].item():.6f}" for name in cfg.task.metric)]
    (args.save_path / "GA_fusion_result.txt").write_text(
        "\t".join(["dataset", *cfg.task.metric]) + "\n" + "\t".join(values) + "\n",
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="InGram label or a dataset directory under my")
    parser.add_argument("--population-dir", type=Path, default=DEFAULT_POPULATION)
    parser.add_argument("--source-datasets", nargs="+", default=SOURCE_DATASETS)
    parser.add_argument("--source-count", type=int, default=23)
    parser.add_argument("--population-size", type=int, default=50)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--eval-repeats", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--crossover-beta", type=float, default=0.1)
    parser.add_argument("--individual-mutation-rate", type=float, default=0.5)
    parser.add_argument("--gene-mutation-rate", type=float, default=0.01)
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--lambda-dir", type=float, default=0.001)
    parser.add_argument("--data-root", type=Path, default=PROJECT / "kg-datasets",
                        help="Native TRIX cache for InGram targets")
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--gpu", default="0", help="Logical CUDA index, or cpu")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.dataset):
        parser.error("dataset must be a single dataset directory name")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in args.source_datasets):
        parser.error("source-datasets must be checkpoint directory names")
    if min(args.population_size, args.source_count, args.eval_repeats, args.batch_size) < 1 or args.turns < 0:
        parser.error("source-count, population-size, eval-repeats and batch-size must be positive and turns nonnegative")
    if not all(0 <= rate <= 1 for rate in (args.individual_mutation_rate, args.gene_mutation_rate)):
        parser.error("mutation rates must be between 0 and 1")
    if not all(math.isfinite(value) and value >= 0 for value in (args.crossover_beta, args.sigma, args.lambda_dir)):
        parser.error("crossover-beta, sigma and lambda-dir must be finite and nonnegative")
    if args.gpu != "cpu" and not re.fullmatch(r"[0-9]+", args.gpu):
        parser.error("gpu must be a nonnegative index or cpu")
    return args


def main():
    args = parse_args()
    if util.get_world_size() != 1:
        raise ValueError("Launch TRIX GA as one Python process")
    device = torch.device("cpu" if args.gpu == "cpu" else f"cuda:{args.gpu}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    names = [name for name in dict.fromkeys(args.source_datasets) if name != args.dataset]
    limit = min(args.source_count, args.population_size)
    if len(names) > limit:
        rng.shuffle(names)
        names = names[:limit]
    if not names:
        raise ValueError("No TRIX source datasets remain after excluding the target")
    pool = args.population_dir.expanduser().resolve()
    sources = [(name, source_checkpoint(pool, name)) for name in names]

    args.save_path = args.save_path.expanduser().resolve()
    args.save_path.mkdir(parents=True, exist_ok=False)
    logger = util.get_root_logger(file=False)
    handler = logging.FileHandler(args.save_path / "log.txt")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    logger.addHandler(handler)
    logger.info("GA options: %s", vars(args))
    cfg, data = prepare_target(args, device, logger)
    model = TRIX(cfg.model.relation_model, cfg.model.entity_model_1, cfg.model.entity_model_2).to(device)
    run_ga(args, cfg, model, data, device, sources, logger, rng)


if __name__ == "__main__":
    main()
