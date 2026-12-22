#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash run_demo.sh [all|kgicl|motif|trix|ultra] [DATASET] [OPTIONS]'
    printf '%s\n' 'Defaults: all four backbones on NL-0. Add --dry-run to check the inputs.'
    printf '%s\n' 'Set PYTHON_BIN to choose Python, or CUDA_VISIBLE_DEVICES to select a GPU.'
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
backbone=all
if [[ $# -gt 0 && "$1" != -* ]]; then
    backbone="$1"
    shift
fi

case "$backbone" in
    kgicl|motif|trix|ultra)
        exec "$python_bin" "$script_dir/run_pretrained.py" "$backbone" "$@"
        ;;
    all)
        for option in "$@"; do
            name="${option%%=*}"
            # argparse also accepts unambiguous abbreviations of --output.
            if [[ "$name" == --?* && --output == "$name"* ]]; then
                printf '%s\n' 'Select one backbone when using --output.' >&2
                exit 2
            fi
        done
        for model in kgicl motif trix ultra; do
            "$python_bin" "$script_dir/run_pretrained.py" "$model" "$@"
        done
        ;;
    *)
        printf 'Unknown backbone: %s\n' "$backbone" >&2
        usage >&2
        exit 2
        ;;
esac
