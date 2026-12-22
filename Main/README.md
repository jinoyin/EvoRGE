# EvoRGE main experiments

Follow the [EvoRGE setup](../README.md#setup) and activate your Python environment. Run from the EvoRGE root.

```bash
bash Main/run_main.sh kgicl NL-0
bash Main/run_main.sh motif NL-25
bash Main/run_main.sh trix NL-50
bash Main/run_main.sh ultra NL-75
```

All four backbones accept the 27 [bundled target datasets](../README.md#main-experiment-data). Omit the dataset to run `NL-0` or add `--dry-run` to print the command. For a short end-to-end check, use two experts, one generation and a population of two.

```bash
NUM_EXPERTS=2 GENERATIONS=1 POPULATION_SIZE=2 bash Main/run_main.sh ultra NL-0
```

## Defaults

All four backbones use embedding grouping, LoRA rank 2, alpha 2, 75 CMA-ES generations, a population of 6 and seed 1024.

| Backbone | Experts | Evaluation batch size | Linear, embedding, LayerNorm sigma |
| --- | ---: | ---: | --- |
| KG-ICL-6L | 8 | 64 | 0.03, 0.10, 0.03 |
| MOTIF | 16 | 512 | 0.10, 0.10, 0.10 |
| TRIX | 8 | 32 | 0.03, 0.10, 0.03 |
| ULTRA | 8 | 512 | 0.03, 0.10, 0.03 |

Use `SEED` or `--seed` to select a different seed. For an ULTRA seed list, set `SEEDS="2048 4096"`. Set `BATCH_SIZE` to adjust evaluation batches. For earlier TRIX NL runs, set `BATCH_SIZE=256`.

Runs write metrics, routing, CMA histories and LoRA adapters under `output/<backbone>/<dataset>/`. Use `--save-path` to specify another output directory. To evaluate saved experts on TEST, pass the same backbone and dataset with `--eval-run RUN_DIRECTORY`.

The launcher uses the Python entry points, pretrained checkpoints and data already under `backbones/` and `data/`. The previous `scripts/run_main.sh` command delegates to this launcher.

## Evaluate the saved experts

From the EvoRGE root, select a backbone, target dataset and seed. The launcher restores the original LoRA adapters and TEST routing on top of the bundled pretrained model and runs TEST inference.

```bash
bash Main/eval_checkpoint.sh ultra NL-0 1024
bash Main/eval_checkpoint.sh ultra NL-0 2048
bash Main/eval_checkpoint.sh ultra NL-0 4096
bash Main/eval_checkpoint.sh motif NL-0 4096
```

All four backbones cover the same 27 target datasets for each of the three seeds. The original MOTIF runs for `NL-0`, `NL-25`, `NL-50`, `NL-75`, `NL-100`, `FB-25` and `FB-50` have 16 experts. The remaining runs have eight. The launcher selects the expert count from the saved run.

Each `Main/checkpoints/<backbone>/<dataset>/seed_<seed>/` directory contains the run configuration, adapters, VALID and TEST routing, and the original metrics in `reference_results.json`. The original single-LoRA fallback is included when used. The [checkpoint index](checkpoints/index.json) lists all 324 runs and the SHA-256 hashes of their pretrained checkpoints and adapters.

Add `--dry-run` to print a command. Set `BATCH_SIZE` to adjust GPU memory use. Results go under `output/<backbone>/<dataset>/`, or to the directory given by `--save-path`.
