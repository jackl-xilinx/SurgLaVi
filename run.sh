#!/usr/bin/env bash
# Usage:
#   ./run.sh --all                          # run every model × backend combination
#   ./run.sh --model SurgCLIP-B --backend inductor
#
# --backend: eager, inductor, inductor-reduce-overhead, inductor-max-autotune
# --model:   SurgCLIP-B

set -euo pipefail

batch_size=4
num_clips=200
num_frames=16

MYHOST=$(hostname)
MACHINE=${MYHOST: -3}

ALL_MODELS=(
    SurgCLIP-B
)

ALL_BACKENDS=(
    eager
    inductor
)

# ── Argument parsing ───────────────────────────────────────────────────────────

run_all=false
arg_model=""
arg_backend=""

usage() {
    sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)       run_all=true ;;
        --model)     arg_model="$2";   shift ;;
        --backend)   arg_backend="$2"; shift ;;
        *) echo "Unknown argument: $1"; usage ;;
    esac
    shift
done

if [[ "${run_all}" == false && ( -z "${arg_model}" || -z "${arg_backend}" ) ]]; then
    usage
fi

if [[ "${run_all}" == true ]]; then
    RUN_MODELS=("${ALL_MODELS[@]}")
    RUN_BACKENDS=("${ALL_BACKENDS[@]}")
else
    RUN_MODELS=("${arg_model}")
    RUN_BACKENDS=("${arg_backend}")
fi

# ── Run selected combinations ──────────────────────────────────────────────────

run_one() {
    local model="$1" backend="$2"
    local csv="synthetic_bench_${model}_${num_clips}clips_${backend}_${MACHINE}.csv"
    local log="inference_${model}_${num_clips}clips_${backend}_${MACHINE}.log"
    echo "=== Running model=${model} backend=${backend} ==="
    python inference.py \
        --model "${model}" \
        --data-source synthetic \
        --num-clips "${num_clips}" \
        --num-frames "${num_frames}" \
        --batch-size "${batch_size}" \
        --half \
        --output "${csv}" \
        --backend "${backend}" \
        --output-format csv \
        |& tee "${log}"
}

for model in "${RUN_MODELS[@]}"; do
    for backend in "${RUN_BACKENDS[@]}"; do
        run_one "${model}" "${backend}"
    done
done

# ── Summarize results ──────────────────────────────────────────────────────────

echo ""
echo "╔══════════════════════════════════════════════════════════════════════════════╗"
printf  "║  %-20s  %-28s  %12s  ║\n" "model" "backend" "clips/s"
echo "╠══════════════════════════════════════════════════════════════════════════════╣"

for model in "${RUN_MODELS[@]}"; do
    for backend in "${RUN_BACKENDS[@]}"; do
        csv="synthetic_bench_${model}_${num_clips}clips_${backend}_${MACHINE}.csv"
        if [[ -f "${csv}" ]]; then
            throughput=$(grep '# throughput_clips_per_s:' "${csv}" | awk '{print $3}')
            printf "║  %-20s  %-28s  %12s  ║\n" "${model}" "${backend}" "${throughput}"
        else
            printf "║  %-20s  %-28s  %12s  ║\n" "${model}" "${backend}" "MISSING"
        fi
    done
done

echo "╚══════════════════════════════════════════════════════════════════════════════╝"
