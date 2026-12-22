# GA-KG

GA-KG evolves full source-model weights using target VALID MRR and evaluates the selected model on TEST. This directory packages the source-model training and GA fusion workflows for KG-ICL-6L, MOTIF, TRIX, and ULTRA.

## Files

- `source_models/` contains the 23 source checkpoints used by each backbone. `sources.json` records their relative paths and SHA-256 digests, along with the selected MOTIF and TRIX epochs.
- `data/kgicl_raw/` contains the original splits recorded in the KG-ICL aligned source manifests. `data/kgicl_sources/` contains the corresponding aligned TRAIN, VALID, and TEST caches.
- `data/native_sources/` contains source splits in the layout used by MOTIF and TRIX. ULTRA uses the shared layouts and the preserved historical NELL-995 raw files in `data/ultra_source_overrides/`.
- `configs/` contains the MOTIF and TRIX source training settings from the original runs.
- Target splits and pretrained initialization weights come from the parent EvoRGE repository's `data/` and `backbones/`.

## Run GA fusion

Follow the [EvoRGE environment setup](../README.md#setup). From the repository root, activate your environment and install the additional training dependency. The examples use a Conda environment named `evorge`. If you used the `.venv` setup, activate it with `source .venv/bin/activate`.

```bash
conda activate evorge
python -m pip install -r GAKG/requirements.txt

CUDA_VISIBLE_DEVICES=0 python GAKG/scripts/run_ga.py kgicl NL-0
CUDA_VISIBLE_DEVICES=0 python GAKG/scripts/run_ga.py motif NL-0
CUDA_VISIBLE_DEVICES=0 python GAKG/scripts/run_ga.py trix NL-0
CUDA_VISIBLE_DEVICES=0 python GAKG/scripts/run_ga.py ultra NL-0
```

Each command accepts all 27 EvoRGE target labels. The defaults are 23 source models, a population of 50, three turns, and seed 1024. Use `--seed 1234` for earlier GA launches that used this seed. Use `--batch-size` to adjust memory use. The selected model and evaluation metrics are written under `GAKG/output/ga/`.

For a short check, use `--source-count 2 --population-size 2 --turns 1 --eval-repeats 1`. Add `--dry-run` to print the command and check the required source checkpoints and target inputs.

## Train a source checkpoint

Pass a backbone and a label from `source_datasets.txt`. For example, this trains on the first WN18RR GraIL split.

```bash
CUDA_VISIBLE_DEVICES=0 python GAKG/scripts/train_source.py motif WN18RR_v1_ind
```

The training launcher writes checkpoints under `GAKG/output/source_training/`. Use `--epochs 1 --max-batches 1` for a short training check. KG-ICL uses the aligned source data and the current KG-ICL fine-tuning script. ULTRA uses the source-training implementation from ULTRA-ACO and its dataset-specific fine-tuning schedule. For some ULTRA datasets, the historical raw files were unavailable and the launcher uses the bundled shared splits. See `original_raw_available` in `sources.json`. The bundled source checkpoints are the original artifacts used for GA fusion. Use them to reproduce a run from the same source population.

See the [third-party notices](../THIRD_PARTY.md) for the backbone code and datasets.
