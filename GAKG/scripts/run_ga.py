"""Fuse the packaged source checkpoints and evaluate on a target graph."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil

from common import BACKBONES, EVORGE, ROOT, SOURCES, require_file, run_python, unpack_cache

GA_ORDER = (
    *(f"WN18RR_v{i}_ind" for i in range(1, 5)),
    *(f"fb237_v{i}_ind" for i in range(1, 5)),
    *(f"nell_v{i}_ind" for i in range(1, 5)),
    "ILPC-large", "ILPC-small", "WN18RR", "NELL-995", "FB15K-237-10", "FB15K-237-20",
    "FB15K-237-50", "ConceptNet", "codex-s", "WD-singer", "NELL23K",
)
TARGET_FILES = ("transductive_train.txt", "inference_graph.txt", "inf_valid.txt", "inf_test.txt")


def target_layout(label):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
        raise ValueError(f"Invalid dataset label: {label}")
    match = re.fullmatch(r"(NL|FB|WK)-([0-9]+)", label)
    family, version = match.groups() if match else ("Local", label)
    return family + "Ingram", version, Path("ingram") / family.lower() / version / "raw"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=BACKBONES)
    parser.add_argument("dataset", nargs="?", default="NL-0")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--population-size", type=int, default=50)
    parser.add_argument("--source-count", type=int, default=23)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-repeats", type=int)
    parser.add_argument("--gpu", type=int, default=0, help="Logical index within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--output", type=Path, help="A new directory for this run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.source_count, args.population_size, args.batch_size) < 1 or args.turns < 0 or args.gpu < 0:
        parser.error("Source count, population and batch size must be positive. Turns and GPU must be nonnegative.")
    if args.source_count > len(SOURCES) or args.source_count > args.population_size:
        parser.error("Source count must fit the source pool and population size.")
    if args.eval_repeats is not None and args.eval_repeats < 1:
        parser.error("Evaluation repeats must be positive.")

    kind, version, layout = target_layout(args.dataset)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    output = (args.output or ROOT / "output" / "ga" / args.backbone / args.dataset / run_id).expanduser().resolve()
    repo = ROOT / "runners" / args.backbone
    pool = ROOT / "source_models" / args.backbone
    data = output / "data"
    ordered_labels = tuple(SOURCES) if args.backbone in {"kgicl", "trix"} else GA_ORDER
    labels = ordered_labels[:args.source_count]
    # KG-ICL selects members from the full recognized pool before applying the limit.
    required_labels = ordered_labels if args.backbone == "kgicl" else labels
    for label in required_labels:
        require_file(ROOT / SOURCES[label][args.backbone]["checkpoint"])

    if args.backbone == "kgicl":
        archive = require_file(EVORGE / "data" / "kgicl_cache" / f"{args.dataset}.tar.gz")
    else:
        raw = EVORGE / "data" / layout
        for name in TARGET_FILES:
            require_file(raw / name)
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=False)
        if args.backbone == "kgicl":
            unpack_cache(archive, data / args.dataset, ("valid", "test"))
        else:
            shutil.copytree(raw, data / layout)

    repeats = args.eval_repeats if args.eval_repeats is not None else (3 if args.backbone == "kgicl" else 1)
    common = ["--data-root", data, "--batch-size", args.batch_size, "--source-count", args.source_count,
              "--seed", args.seed, "--save-path", output / "results"]
    if args.backbone in {"kgicl", "trix"}:
        entry = repo / ("src/run_genome_update_ab.py" if args.backbone == "kgicl" else "script/run_GA.py")
        options = ["--dataset", args.dataset, "--population-dir", pool, "--population-size", args.population_size,
                   "--turns", args.turns, "--eval-repeats", repeats]
        options += ["--device", f"cuda:{args.gpu}"] if args.backbone == "kgicl" else ["--gpu", args.gpu]
    else:
        motif = args.backbone == "motif"
        entry = repo / "script/run_GA.py"
        config = repo / "config/inductive" / ("MOTIF_inference.yaml" if motif else "inference.yaml")
        sources = list(labels) if motif else [SOURCES[label]["ultra"]["name"] for label in labels]
        options = ["-c", config, "--dataset", kind, "--version", json.dumps(version),
                   "--checkpoint_base_dir", pool, "--source_datasets", *sources,
                   "--gpus", json.dumps([args.gpu]), "--epochs", 0, "--bpe", "null", "--ckpt", "null",
                   "--population_size", args.population_size, "--num_turns", args.turns, "--eva_num", repeats,
                   "--individual_mutation_rate", 0.5, "--lambda_dir", 0.001]
    run_python(args.backbone, entry, [*common, *options], output=output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
