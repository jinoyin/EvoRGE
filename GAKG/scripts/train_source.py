"""Train a source checkpoint using the bundled source splits and pretrained initialization."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil

import yaml

from common import BACKBONES, EVORGE, ROOT, SOURCES, require_file, run_python, unpack_cache

BASE_CHECKPOINTS = {
    "kgicl": "kgicl/checkpoint/KG-ICL-6L/model_best.tar",
    "motif": "motif/ckpts/motif_3g.pth",
    "trix": "trix/ckpts/model_epoch_4.pth",
    "ultra": "ultra/ckpts/ultra_4g.pth",
}


def ultra_config(source, repo, checkpoint, gpu):
    from jinja2 import Template

    kind = "inductive" if source["version"] is not None else "transductive"
    template = Template((repo / "config" / f"{kind}.yaml").read_text(encoding="utf-8"))
    return yaml.safe_load(template.render(
        dataset=source["class"], version=json.dumps(source["version"]),
        epochs=source["epochs"], bpe=json.dumps(source["batches_per_epoch"]),
        gpus=json.dumps([gpu]), ckpt=json.dumps(str(checkpoint)),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=BACKBONES)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output", type=Path, help="A new directory for this source training run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpu < 0 or any(value is not None and value < 1
                           for value in (args.epochs, args.batch_size, args.max_batches)):
        parser.error("Epochs, batch size and max batches must be positive. GPU must be nonnegative.")

    backend, name = args.backbone, args.dataset
    metadata = SOURCES[name]
    source = metadata[backend]
    checkpoint = require_file(EVORGE / "backbones" / BASE_CHECKPOINTS[backend])
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    output = (args.output or ROOT / "output" / "source_training" / backend / name / run_id).expanduser().resolve()
    data = output / "data"
    repo = ROOT / "runners" / ("ultra_source" if backend == "ultra" else backend)

    if backend == "kgicl":
        archive = require_file(ROOT / "data" / "kgicl_sources" / f"{name}.tar.gz")
        entry = repo / "src/finetune.py"
        options = ["--checkpoint_path", checkpoint.parent, "--train_dataset_list", name,
                   "--valid_dataset_list", name, "--test_dataset_list", name,
                   "--data_path", data, "--gpu", args.gpu, "--seed", args.seed,
                   "--save_path", output / "checkpoints", "--log_path", output / "logs",
                   "--results_path", output / "metrics.jsonl"]
        for setting, flag in ((args.epochs, "--n_epochs"), (args.batch_size, "--train_batch_size"),
                              (args.max_batches, "--max_step")):
            if setting is not None:
                options.extend((flag, setting))
        if not args.dry_run:
            output.mkdir(parents=True, exist_ok=False)
            unpack_cache(archive, data / name, ("train", "valid", "test"))
    else:
        raw = ROOT / (source["data"] if backend == "ultra" else metadata["native_data"])
        if not raw.is_dir():
            raise FileNotFoundError(raw)
        if backend == "ultra":
            cfg = ultra_config(source, repo, checkpoint, args.gpu)
        else:
            cfg = json.loads(require_file(ROOT / source["config"]).read_text(encoding="utf-8"))
        cfg["dataset"]["root"] = str(data)
        cfg["output_dir"] = str(output / "native")
        cfg["checkpoint"] = str(checkpoint)
        cfg["train"]["gpus"] = [args.gpu]
        for setting, field in ((args.epochs, "num_epoch"), (args.batch_size, "batch_size"),
                               (args.max_batches, "batch_per_epoch")):
            if setting is not None:
                cfg["train"][field] = setting
        when = output / "config.yaml"
        entry = repo / ("src/run_entity.py" if backend == "trix" else "script/run.py")
        options = ["-c", when, "-s", args.seed]
        if args.dry_run:
            print(f"{name}: {cfg['dataset']['class']}, {cfg['train']['num_epoch']} epochs, "
                  f"batch {cfg['train']['batch_size']}, batches per epoch {cfg['train']['batch_per_epoch']}")
        else:
            output.mkdir(parents=True, exist_ok=False)
            shutil.copytree(raw, data)
            when.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    run_python(backend + "_source", entry, options, output=output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
