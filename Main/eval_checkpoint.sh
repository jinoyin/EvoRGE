#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash Main/eval_checkpoint.sh {kgicl|motif|trix|ultra} DATASET {1024|2048|4096} [RUNNER OPTIONS]'
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac

if (( $# < 3 )); then
    usage >&2
    exit 2
fi
backbone="$1"
dataset="$2"
seed="$3"
shift 3

case "$backbone" in
    kgicl|motif|trix|ultra) ;;
    *) usage >&2; exit 2 ;;
esac
case "$seed" in
    1024|2048|4096) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ ! "$dataset" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Invalid dataset label: %s\n' "$dataset" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
run="$script_dir/checkpoints/$backbone/$dataset/seed_$seed"
if [[ ! -s "$run/run.json" || ! -s "$run/routing.json" ]]; then
    printf 'No bundled expert run for %s %s with seed %s. See Main/README.md.\n' "$backbone" "$dataset" "$seed" >&2
    exit 2
fi
cd -- "$script_dir/.."
exec bash "$script_dir/run_main.sh" "$backbone" "$dataset" --eval-run "$run" "$@"
