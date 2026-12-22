"""Evaluate an EvoRGE backbone's pretrained checkpoint on the target TEST split."""

import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
EVORGE = ROOT.parent
BACKBONES = {
    "kgicl": ("checkpoint/KG-ICL-6L/model_best.tar", "shell", 64),
    "motif": ("ckpts/motif_3g.pth", "script", 16),
    "trix": ("ckpts/model_epoch_4.pth", "script", 32),
    "ultra": ("ckpts/ultra_4g.pth", "script", 16),
}
RAW_FILES = ("transductive_train.txt", "inference_graph.txt", "inf_valid.txt", "inf_test.txt")


def require_file(file):
    if not file.is_file() or not file.stat().st_size:
        raise FileNotFoundError(f"Missing or empty file: {file}")
    return file


def evaluate_kgicl(runner, settings, device, archive, data_root, label):
    with tarfile.open(archive, "r:gz") as cache:
        cache.extractall(data_root / label, filter="data")
    model, native, provenance = runner.load_model(settings, device)
    test_dir = data_root / label / "test"
    loader = runner.DataLoader(native, str(test_dir), label)
    protocol = loader.kg.protocol
    if (protocol["dataset"], protocol["part"], protocol["background_sources"]) != (label, "test", ["inference"]):
        raise ValueError(f"Unexpected aligned TEST protocol in {test_dir}")
    scores = runner.evaluate(model, loader)
    tail = loader.kg.data[:, 1] < loader.kg.relation_num // 2
    metrics = runner.metric_values(scores.ranks, scores.negatives)
    metrics.update({
        key + "-tail": value for key, value in
        runner.metric_values(scores.ranks[tail], scores.negatives[tail]).items()
    })
    return {
        "metrics": metrics,
        "num_rankings": int(scores.ranks.size),
        "checkpoint_provenance": provenance,
        "test_protocol": protocol["policy"],
        "test_query_sha256": protocol["query_sha256"],
        "shot": settings.shot,
    }


def evaluate_ingram(runner, settings, device, raw, layout, data_root, backend):
    import torch
    from torch_geometric.data import Data

    staged_raw = data_root / layout
    staged_raw.mkdir(parents=True)
    for name in RAW_FILES:
        shutil.copyfile(raw / name, staged_raw / name)
    cfg = runner.experiment_config(settings)
    cfg.dataset.root = str(data_root)
    cfg.train.batch_size = settings.batch_size
    cfg.task.metric.remove("log-discount")

    if backend == "motif":
        dataset = runner.util.build_dataset(cfg, device=device)
    else:
        dataset = runner.util.build_dataset(cfg)
    valid, test = dataset[1].to(device), dataset[2].to(device)
    if test.target_edge_type.numel() == 0:
        raise ValueError("TEST has no queries")

    # Rank every TEST triple against all entities with MSG, VALID and TEST filtered.
    filtered = Data(
        edge_index=torch.cat((valid.edge_index, valid.target_edge_index, test.target_edge_index), dim=1),
        edge_type=torch.cat((valid.edge_type, valid.target_edge_type, test.target_edge_type)),
        num_nodes=test.num_nodes,
    )
    model = runner.new_model(cfg)
    checkpoint = torch.load(settings.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    scores = runner.evaluate_valid(cfg, model, test, filtered)
    return {"metrics": runner.all_metrics(cfg, scores), "num_rankings": scores.ranks.numel()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=BACKBONES)
    parser.add_argument("dataset", nargs="?", default="NL-0", help="Bundled target label")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--gpu", type=int, default=0, help="Logical index within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--checkpoint", type=Path, help="Override the bundled checkpoint")
    parser.add_argument("--output", type=Path, help="A new directory for this evaluation")
    parser.add_argument("--dry-run", action="store_true", help="Check the input paths and print the run settings")
    args = parser.parse_args()
    if not (0 <= args.seed < 2**32):
        parser.error("Seed must be an integer from 0 to 4294967295.")
    if args.gpu < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("GPU must be nonnegative and batch size must be positive.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.dataset):
        parser.error(f"Invalid dataset label: {args.dataset}")

    backend, label = args.backbone, args.dataset
    checkpoint_path, runner_dir, default_batch = BACKBONES[backend]
    backbone = EVORGE / "backbones" / backend
    checkpoint = require_file((args.checkpoint or backbone / checkpoint_path).expanduser().resolve())
    match = re.fullmatch(r"(NL|FB|WK)-([0-9]+)", label)
    family, version = match.groups() if match else ("Local", label)
    layout = Path("ingram") / family.lower() / version / "raw"
    if backend == "kgicl":
        source = require_file(EVORGE / "data" / "kgicl_cache" / f"{label}.tar.gz")
    else:
        source = EVORGE / "data" / layout
        for name in RAW_FILES:
            require_file(source / name)
    device_name = f"cuda:{args.gpu}"
    batch_size = args.batch_size if args.batch_size is not None else default_batch
    checkpoint_ref = checkpoint.relative_to(EVORGE) if checkpoint.is_relative_to(EVORGE) else checkpoint
    run = {
        "backbone": backend, "dataset": label, "split": "test", "mode": "pretrained",
        "checkpoint": str(checkpoint_ref), "seed": args.seed, "batch_size": batch_size,
        "device": device_name, "optimizer_steps": 0,
    }
    if args.dry_run:
        print(json.dumps({**run, "data": str(source.relative_to(EVORGE))}, indent=2))
        return

    os.environ.setdefault("MAX_JOBS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(EVORGE / ".torch_extensions" / backend))
    import numpy as np
    import torch

    if args.gpu >= torch.cuda.device_count():
        parser.error(f"CUDA device {args.gpu} is unavailable. Check CUDA_VISIBLE_DEVICES.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(device_name)
    sys.path.insert(0, str(backbone / runner_dir))
    runner = importlib.import_module("run_lora_relation_group_experts_cma")
    settings = SimpleNamespace(
        checkpoint=checkpoint, dataset=f"{family}Ingram", version=version, batch_size=batch_size,
        shot=5, use_rspmm=False,
    )
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    output = (args.output or ROOT / "output" / backend / label / run_id).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="data-", dir=output) as temporary:
        data_root = Path(temporary)
        if backend == "kgicl":
            run.update(evaluate_kgicl(runner, settings, device, source, data_root, label))
        else:
            run.update(evaluate_ingram(runner, settings, device, source, layout, data_root, backend))
    result = output / "metrics.json"
    result.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result.read_text(encoding="utf-8"), end="")
    print(f"Saved metrics to {result}")


if __name__ == "__main__":
    main()
