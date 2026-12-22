# Zero-shot pretrained baseline

Run pretrained entity prediction on the 27 EvoRGE target datasets. Each run loads the backbone checkpoint directly and reports filtered ranking metrics for head and tail prediction on TEST. The default seed is 1024.

## Run an NL demo

Follow the [EvoRGE setup](../README.md#setup) and run from the repository root with the environment active.

```bash
CUDA_VISIBLE_DEVICES=0 python ZeroShot/run_pretrained.py kgicl NL-0
CUDA_VISIBLE_DEVICES=0 python ZeroShot/run_pretrained.py motif NL-0
CUDA_VISIBLE_DEVICES=0 python ZeroShot/run_pretrained.py trix NL-0
CUDA_VISIBLE_DEVICES=0 python ZeroShot/run_pretrained.py ultra NL-0
```

The shell launcher runs all four backbones on `NL-0` by default. Pass a backbone and a dataset to run a single evaluation.

```bash
bash ZeroShot/run_demo.sh
bash ZeroShot/run_demo.sh ultra NL-25 --dry-run
```

Omit the dataset to select `NL-0`. Add `--dry-run` to verify the input paths and print the settings. Use `--batch-size` to adjust GPU memory use. The launcher writes `metrics.json` under `ZeroShot/output/<backbone>/<dataset>/<run>/`. The metrics include MRR and Hits@1, Hits@3 and Hits@10.

## Checkpoints and evaluation batches

| Backbone | Checkpoint under `backbones/` | Batch size |
| --- | --- | ---: |
| KG-ICL-6L | `kgicl/checkpoint/KG-ICL-6L/model_best.tar` | 64 |
| MOTIF | `motif/ckpts/motif_3g.pth` | 16 |
| TRIX | `trix/ckpts/model_epoch_4.pth` | 32 |
| ULTRA | `ultra/ckpts/ultra_4g.pth` | 16 |

KG-ICL uses the aligned TEST cache in `data/kgicl_cache/`, five prompt shots and its torch-scatter backend. The other three backbones load the native splits in `data/ingram/` and use MSG, VALID and TEST triples to filter candidate ranks. Only MSG edges enter the inference graph. The target data and pretrained checkpoints are shared with the main EvoRGE experiments.
