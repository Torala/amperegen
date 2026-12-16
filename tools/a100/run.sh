#!/usr/bin/env bash
# Run outside the deployed instance. No server launches or changes to the bundle.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
bundle=$(realpath -- "${1:?Usage: run.sh BUNDLE [plan|fast|slow] [GPU_INDEX]}")
mode=${2:-plan}
gpu=${3:-0}
probe=${PROBE:-"$here/../../build/sm80/amperegen_test"}
visits=${VISITS:-"$here/visits.txt"}
candidates=${CANDIDATES:-b4,b6,control}
case "$mode" in
    plan|fast) reps=3 ;;
    slow) reps=7 ;;
    *) echo "Expected plan, fast or slow" >&2; exit 2 ;;
esac
[[ "$gpu" =~ ^[0-9]+$ && -x "$probe" && -s "$visits" ]] || {
    echo "Check GPU index, probe and visits file" >&2; exit 2;
}
[[ ",$candidates," == *,control,* ]] || { echo "Include the b8 control" >&2; exit 2; }
if [[ -d "$bundle/runtime/lib/amperegen" ]]; then
    export LD_LIBRARY_PATH="$bundle/runtime/lib/amperegen:${LD_LIBRARY_PATH:-}"
fi
unset AMPEREGEN_QWEN4_DFLASH_LM_HEAD AMPEREGEN_QWEN4_DENSE_FP8 AMPEREGEN_QWEN4_DENSE_FP8_MASK
target="$bundle/03-models/Qwen4-35B-A3B-NVFP4"
draft="$bundle/03-models/Qwen4-35B-A3B-DFlash2"
args=(--probe-qwen4-dflash --model-dir "$target" --draft-dir "$draft"
      --visit-file "$visits" --base b8 --cands "$candidates" --proj dflash
      --max-new 128 --warmup 1 --reps "$reps")
if [[ "$mode" == plan ]]; then
    exec "$probe" "${args[@]}" --plan-only
fi

# This experiment is scoped to one idle, full 40 GB A100.
card=$(nvidia-smi -i "$gpu" --query-gpu=uuid,name,memory.total,memory.free,driver_version --format=csv,noheader,nounits)
IFS=, read -r uuid name total free driver <<< "$card"
[[ "$uuid" == GPU-* && "$name" == *A100* && "$total" =~ ^[[:space:]]*[0-9]+$ &&
   "$free" =~ ^[[:space:]]*[0-9]+$ ]] && ((total >= 39000 && total <= 42000 && free >= 35000)) || {
    echo "Expected A100 40 GB with at least 35000 MiB free" >&2; exit 2;
}
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
mig=$(nvidia-smi -i "$gpu" --query-gpu=mig.mode.current --format=csv,noheader)
[[ -z "$apps" && "$mig" == Disabled ]] || {
    echo "Need an idle GPU with MIG disabled" >&2; exit 2;
}
export CUDA_VISIBLE_DEVICES="$uuid"
out=$(mktemp -d "./a100-$mode-XXXXXXXX")
printf 'Results: %s\n' "$out"
{
    date -u
    printf '%s\n' "$card"
    printf '%q ' "$probe" "${args[@]}"; printf '\n'
    sha256sum "$probe" "$visits" "$target/config.json" "$draft/config.json"
    nvidia-smi -i "$gpu" --query-gpu=power.limit,clocks.current.sm,clocks.current.memory,temperature.gpu --format=csv
} > "$out/manifest.txt"
"$probe" "${args[@]}" 2>"$out/engine.log" | tee "$out/probe.log"
if [[ -n "${KIT:-}" ]]; then
    python3 "$here/report.py" "$out/probe.log" --kit "$KIT" | tee "$out/report.json"
fi
