# EvoRGE

EvoRGE adapts a pretrained knowledge graph backbone for inductive entity prediction. It clusters VALID relations using backbone embeddings and fits a LoRA expert for each group with diagonal CMA-ES. CMA-ES uses filtered log-discount as its fitness, and the run selects expert checkpoints by VALID MRR. The selected experts are routed to TEST queries using the backbone's relation representations.

## Architecture

![EvoRGE architecture showing relation-grouped CMA-ES adaptation and query-conditioned expert routing](assets/architecture.png)

## Setup

Use Linux x86-64 with Bash, Conda, and an NVIDIA GPU with a compatible driver. The four NL-0 GPU smoke tests ran in the `trix_safe` Conda environment on an NVIDIA H800. The environment uses Python 3.10, PyTorch 2.1.0 CUDA 12.1 wheels (`cu121`), PyG 2.4.0, and CUDA Toolkit 12.8 to compile the extensions.

### Create the Conda environment

Run these commands from the repository root.

```bash
conda create --name trix_safe --override-channels \
  -c nvidia/label/cuda-12.8.1 -c nvidia -c conda-forge \
  python=3.10 pip cuda-toolkit=12.8.1 cuda-version=12.8 \
  gcc_linux-64=11.4 gxx_linux-64=11.4
conda activate trix_safe
export CUDA_HOME="$CONDA_PREFIX"
```

### Install PyTorch and the Python dependencies

Use matching CUDA 12.1 wheels for PyTorch, `torch-scatter`, and `torch-sparse`. The CUDA Toolkit installed above supplies `nvcc` for compiling the custom kernels.

```bash
python -m pip install torch==2.1.0+cu121 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-index --no-deps \
  --find-links https://data.pyg.org/whl/torch-2.1.0+cu121.html \
  torch-scatter==2.1.2+pt21cu121 torch-sparse==0.6.18+pt21cu121
python -m pip install -r requirements.txt
```

Check the compiler and confirm that PyTorch can see the GPU.

```bash
nvcc --version
python -c 'import torch, torch_geometric, torch_scatter, torch_sparse; assert torch.cuda.is_available(); print(torch.__version__, torch_geometric.__version__, torch.cuda.get_device_name(0))'
```

For upstream background on PyTorch and PyG dependencies and `rspmm` compilation, see the [ULTRA installation guide](https://github.com/DeepGraphLearning/ULTRA#installation).

## NL demos

```bash
bash scripts/run_main.sh kgicl NL-0
bash scripts/run_main.sh motif NL-25
bash scripts/run_main.sh trix  NL-50
bash scripts/run_main.sh ultra NL-75
```

Any backbone can run `NL-0`, `NL-25`, `NL-50`, `NL-75` or `NL-100`. Omit the dataset to select `NL-0`. Add `--dry-run` to print the command. For a short end-to-end check, run `NUM_EXPERTS=2 GENERATIONS=1 POPULATION_SIZE=2 SEED=1024 bash scripts/run_main.sh ultra NL-0`.

The defaults follow the four main launchers. All use embedding grouping, LoRA rank 2, alpha 2, 75 generations and population 6.

| Backbone | Experts | Evaluation batch size | Linear, Embedding, LayerNorm sigma | Seeds |
| --- | ---: | ---: | --- | --- |
| KG-ICL-6L | 8 | 64 | 0.03, 0.10, 0.03 | 1024 |
| MOTIF | 8/16 | 512 | 0.10, 0.10, 0.10/0.03, 0.10, 0.03 | 1024 |
| TRIX | 8 | 32 | 0.03, 0.10, 0.03 | 1024 |
| ULTRA | 8 | 512 | 0.03, 0.10, 0.03 | 1024 |

TRIX uses the main launcher's batch default. Set `BATCH_SIZE=256` to match the earlier NL runs, or `BATCH_SIZE=1024` to use the original large-batch launcher setting. Set `SEED` for one seed or `SEEDS="2048 4096"` for an ULTRA seed list. `--save-path` selects an output directory. By default, runs write metrics, routing, per-expert CMA histories and LoRA adapters under `output/`.

## Main experiment data

The bundle contains the 13 InGram variants and 14 local inductive splits used by the four main launchers. Run an individual split by label, for example `bash scripts/run_main.sh motif FB-25` or `bash scripts/run_main.sh ultra wikidata_locv2-ind`.

- `data/ingram/` holds the shared raw splits for MOTIF, TRIX and ULTRA. InGram variants use the original message graph, VALID and TEST. Local datasets preserve the original launchers' mapping of `train.txt` to their inference graph.
- `data/kgicl_cache/` holds the original KG-ICL aligned VALID and TEST caches. The launcher unpacks a selected dataset on first use. For local datasets, KG-ICL uses the original `train.txt` as its inference background. The original `observe.txt` is kept for provenance because it may contain VALID triples.
- `backbones/` holds the four entity-prediction implementations, their experiment entry points, and the corresponding pretrained checkpoints.

To use a different data root, set `DATA_ROOT` to the parent of `ingram/` for MOTIF, TRIX or ULTRA, or to the directory containing unpacked dataset caches for KG-ICL. `BASE_CHECKPOINT` selects a compatible pretrained checkpoint. To evaluate a saved experiment, select the same backbone and dataset and append `--eval-run RUN_DIRECTORY`. For ULTRA on `wikidata_locv2-ind`, the launcher uses the pretrained model for TEST queries with no expert route, matching the source launcher.

## Rebuild KG-ICL caches

KG-ICL needs aligned graph files and relation prompt subgraphs. The launcher unpacks the bundled cache when it first runs a dataset. To rebuild VALID and TEST from the shared raw triples, use the preprocessing entry point in `backbones/kgicl/datasets/`.

```bash
python backbones/kgicl/datasets/prepare.py --datasets NL-0 --device cuda:0
bash scripts/run_main.sh kgicl NL-0
```

Preprocessing defaults to CPU, seed 1234, and up to 25 three-hop prompt examples per relation. Pass multiple labels after `--datasets` to prepare multiple splits. Use `--raw-root` to select a different parent of `ingram/`, and `--output-root` to write caches elsewhere. To run with a cache at a custom location, pass that directory as `DATA_ROOT` to the launcher. If a dataset cache already exists, `--overwrite` rebuilds it and keeps the previous version as `<dataset>.previous`.

The six compressed training split files under `data/kgicl_pretraining/` reproduce the upstream diagnostic for queries overlapping known pretraining data. The experiment uses the full VALID and TEST query lists. The preprocessing backend can change the serialization order of prompt edges. Use the bundled cache to reuse the original prompt files.

See [third-party sources and distribution status](THIRD_PARTY.md) before publishing the bundle.
