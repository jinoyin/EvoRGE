#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash scripts/run_main.sh {kgicl|motif|trix|ultra} [DATASET] [--dry-run] [RUNNER OPTIONS]'
    printf '%s\n' 'DATASET defaults to NL-0. Select NL-0/25/50/75/100, FB-25/50/75/100, WK-25/50/75/100 or a bundled local dataset.'
    printf '%s\n' 'Set PYTHON_BIN, SAVE_ROOT, DATA_ROOT, BASE_CHECKPOINT, BATCH_SIZE, NUM_EXPERTS, GENERATIONS or SEED to override defaults.'
}

if [[ $# == 0 || "$1" == --help || "$1" == -h ]]; then
    usage
    exit 0
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
backbone="$1"
shift
label=NL-0
if [[ $# != 0 && "$1" != -* ]]; then
    label="$1"
    shift
fi
subdir=script
experts=8
linear_sigma=0.03
layernorm_sigma=0.03
case "$backbone" in
    kgicl) subdir=shell ;;
    motif) experts=16; linear_sigma=0.1; layernorm_sigma=0.1 ;;
    trix|ultra) ;;
    *) usage >&2; exit 2 ;;
esac

if [[ "$label" =~ ^(NL|FB|WK)-([0-9]+)$ ]]; then
    family="${BASH_REMATCH[1]}Ingram"
    layout="${BASH_REMATCH[1],,}"
    version="${BASH_REMATCH[2]}"
elif [[ "$label" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    family=LocalIngram
    layout=local
    version="$label"
else
    printf 'Invalid dataset label %s\n' "$label" >&2
    exit 2
fi

dry_run="${DRY_RUN:-0}"
replay=0
single_seed="${SEED:-}"
save_path=
extra=()
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=1 ;;
        --eval-run|--eval-run=*) replay=1; extra+=("$1") ;;
        --seed|--save-path)
            if [[ -z "${2:-}" || "$2" == --* ]]; then
                printf '%s requires a value\n' "$1" >&2
                exit 2
            fi
            if [[ "$1" == --seed ]]; then single_seed="$2"; else save_path="$2"; fi
            shift ;;
        --seed=*) single_seed="${1#*=}" ;;
        --save-path=*) save_path="${1#*=}" ;;
        --dataset|--dataset=*|--version|--version=*|--data-root|--data-root=*)
            printf 'Select the dataset with DATASET and the data root with DATA_ROOT.\n' >&2
            exit 2 ;;
        *) extra+=("$1") ;;
    esac
    shift
done

runner="$root/backbones/$backbone/$subdir/run_lora_relation_group_experts_cma.py"
if [[ "$backbone" == kgicl ]]; then
    data_root="${DATA_ROOT:-$root/data/kgicl_aligned}"
    cache="$data_root/$label"
    archive="$root/data/kgicl_cache/$label.tar.gz"
    if [[ -z "${DATA_ROOT:-}" && ! -d "$cache" ]]; then
        if [[ ! -s "$archive" ]]; then
            printf 'Missing KG-ICL cache archive %s\n' "$archive" >&2
            printf 'From EvoRGE, build it with: python backbones/kgicl/datasets/prepare.py --datasets %q\n' "$label" >&2
            exit 2
        fi
        if [[ "$dry_run" != 1 ]]; then
            mkdir -p -- "$data_root"
            unpack="$(mktemp -d "$data_root/.$label.XXXXXXXX")"
            trap 'rm -rf -- "$unpack"' EXIT
            tar -xzf "$archive" -C "$unpack"
            if ! mv -T -- "$unpack" "$cache" 2>/dev/null && [[ ! -d "$cache" ]]; then
                printf 'Could not install KG-ICL cache %s\n' "$cache" >&2
                exit 1
            fi
        fi
    else
        for split in valid test; do
            [[ -s "$cache/$split/protocol.json" ]] || { printf 'Missing %s protocol for %s\n' "$split" "$label" >&2; exit 2; }
        done
    fi
else
    data_root="${DATA_ROOT:-$root/data}"
    raw="$data_root/ingram/$layout/$version/raw"
    files=(inference_graph.txt inf_valid.txt inf_test.txt)
    [[ "$backbone" != ultra ]] || files+=(transductive_train.txt)
    for file in "${files[@]}"; do
        [[ -s "$raw/$file" ]] || { printf 'Missing or empty split %s\n' "$raw/$file" >&2; exit 2; }
    done
fi

args=("${PYTHON_BIN:-python}" "$runner" --dataset "$family" --version "$version" --data-root "$data_root"
      --num-experts "${NUM_EXPERTS:-$experts}" --grouping embedding --rank "${LORA_RANK:-2}" --alpha "${LORA_ALPHA:-2}"
      --linear-sigma "${LINEAR_SIGMA:-$linear_sigma}" --embedding-sigma "${EMBEDDING_SIGMA:-0.1}"
      --layernorm-sigma "${LAYERNORM_SIGMA:-$layernorm_sigma}"
      --generations "${GENERATIONS:-75}" --population-size "${POPULATION_SIZE:-6}")
[[ -z "${BASE_CHECKPOINT:-}" ]] || args+=(--checkpoint "$BASE_CHECKPOINT")
[[ -z "${BATCH_SIZE:-}" ]] || args+=(--batch-size "$BATCH_SIZE")

if [[ "$backbone" == ultra && "$label" == wikidata_locv2-ind && "$replay" == 0 ]]; then
    use_base_fallback=1
    for flag in "${extra[@]}"; do
        case "$flag" in --fallback-run|--fallback-run=*|--fallback-root|--fallback-root=*) use_base_fallback=0 ;; esac
    done
    if (( use_base_fallback )); then args+=(--pretrained-fallback); fi
fi

if (( replay )); then
    seeds=("")
elif [[ "$backbone" == ultra ]]; then
    read -r -a seeds <<< "${single_seed:-${SEEDS:-1024}}"
else
    seeds=("${single_seed:-1024}")
fi
if [[ ${#seeds[@]} == 0 ]]; then
    printf 'Select at least one seed.\n' >&2
    exit 2
fi
if (( ! replay )); then
    declare -A seen_seeds=()
    for index in "${!seeds[@]}"; do
        seed="${seeds[$index]}"
        if [[ ! "$seed" =~ ^0*([1-9][0-9]*)$ ]]; then
            printf 'Invalid seed %s. Use positive integers.\n' "$seed" >&2
            exit 2
        fi
        seed="${BASH_REMATCH[1]}"
        if [[ -n "${seen_seeds[$seed]:-}" ]]; then
            printf 'Duplicate seed %s\n' "$seed" >&2
            exit 2
        fi
        seen_seeds[$seed]=1
        seeds[$index]="$seed"
    done
fi

export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$root/.torch_extensions/$backbone}"
export MAX_JOBS="${MAX_JOBS:-2}"
export PYTHONUNBUFFERED=1
save_path="${save_path:-${SAVE_ROOT:-$root/output}/$backbone/$label/$(date +%Y%m%d_%H%M%S)_$$}"
for seed in "${seeds[@]}"; do
    command_line=("${args[@]}")
    destination="$save_path"
    if [[ -n "$seed" ]]; then command_line+=(--seed "$seed"); fi
    if (( ${#seeds[@]} > 1 )); then destination="$save_path/seed_$seed"; fi
    command_line+=(--save-path "$destination" "${extra[@]}")
    printf 'Command:'
    printf ' %q' "${command_line[@]}"
    printf '\n'
    if [[ "$dry_run" != 1 ]]; then "${command_line[@]}"; fi
done
