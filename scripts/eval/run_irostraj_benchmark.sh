#!/usr/bin/env bash
# Launch from a data workspace, with PYTHONPATH pointing at the checkout.
# The input manifests must have been created by iros_routes.
set -euo pipefail
: "${MODEL:?Set MODEL to the released DualVLN checkpoint}"
: "${OUT:?Set OUT to an experiment directory}"
src=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" INTERNVL_ATTN_IMPLEMENTATION=sdpa
export INTERNVL_S1_RGB_GRAPH=1 INTERNVL_S1_CUDA_GRAPH=1 INTERNVL_S1_FAST_PATH=1
export INTERNVL_VECTORIZED_VISION=1 INTERNVL_QUERY_ORDER=prefill INTERNVL_GOAL_MODE=direct
export TOKENIZERS_PARALLELISM=false
unset INTERNVL_PLANNING_MEMORY_ADAPTER INTERNVL_TRAJECTORY_CONFIG INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE
unset INTERNVL_S1_NOISE INTERNVL_MEMORY_ISOLATE INTERNVL_MEMORY_GAIN INTERNVL_S1_EULER_STEPS
unset INTERNVL_S2_MAX_AGE_MS INTERNVL_S2_MAX_AGE_TICKS INTERNVL_VISUAL_HISTORY_MODE INTERNVL_SNAPSHOT_HISTORY
mkdir -p "$OUT/metrics" "$OUT/lat_test"
routes="${ROUTES:-data/r2}"
arm() {
    local label=$1 steps=$2 noise=$3 order=$4
    echo "$(date -Is) start $label"
    INTERNVL_S1_EULER_STEPS="$steps" INTERNVL_S1_NOISE="$noise" \
        python -u -m scripts.eval.record_irostraj --routes "$routes" --model "$MODEL" \
        --split test --limit-per-scene 6 --plan-stride 6 --sensor-stride 1 --seed "${SEED:-42}" \
        --orders "$order" --output "$OUT/$label" --resume >"$OUT/$label.log" 2>&1
}
pair() {
    local name=${1//\//_}--${2//\//_}
    python -m scripts.eval.paired_prefix --a "$OUT/$1" --b "$OUT/$2" --output "$OUT/metrics/joint_$name.json" >/dev/null
    python -m scripts.eval.compare_recordings --a "$OUT/$1" --b "$OUT/$2" --turn-threshold-deg 5 \
        --output "$OUT/metrics/$name.json" >/dev/null
}
timed() {
    local name=$1 vis=$2 steps=$3 rate=$4 snapshot=$5
    echo "$(date -Is) start $name"
    INTERNVL_VECTORIZED_VISION="$vis" INTERNVL_S1_EULER_STEPS="$steps" INTERNVL_SNAPSHOT_HISTORY="$snapshot" \
        python -u -m scripts.eval.probe_goal_stream --model "$MODEL" --episodes "$OUT/timing/test_warm.jsonl" \
        --output "$OUT/lat_test/$name.jsonl" --duration-s 7 --max-poll-hz "$rate" --replay-rgb \
        --seed 42 >"$OUT/lat_test/$name.log" 2>&1
}
case "${1:-}" in
    motion)
        arm t10 10 independent prefill
        arm t4s 4 shared prefill
        arm t4 4 independent prefill
        arm t4sa 4 shared_antithetic prefill
        arm t10c 10 independent cached
        ;;
    memory)
        export INTERNVL_PLANNING_MEMORY_ADAPTER="$OUT/memory.safetensors" INTERNVL_MEMORY_ISOLATE=1
        export INTERNVL_MEMORY_GAIN=0.25
        arm t10m 10 independent prefill
        ;;
    metrics)
        pair t10/prefill t4s/prefill
        pair t10/prefill t4/prefill
        pair t4/prefill t4s/prefill
        pair t4/prefill t4sa/prefill
        pair t10/prefill t10c/cached
        python -m scripts.eval.moving_replay --input "$OUT"/t10/prefill/*.npz --turn-threshold-deg 5 \
            --output "$OUT/metrics/t10_prefill.json" >/dev/null
        ;;
    memory-metrics)
        pair t10/prefill t10m/prefill
        ;;
    timing)
        for split in test dev; do
            python -m scripts.eval.record_irostraj --routes "$routes" --split "$split" --limit-per-scene 2 \
                --timing-list --output "$OUT/timing/$split.jsonl"
        done
        { head -n 1 "$OUT/timing/dev.jsonl"; cat "$OUT/timing/test.jsonl"; } >"$OUT/timing/test_warm.jsonl"
        timed baseline 0 10 30 0
        timed vectorized 1 10 30 0
        timed four 1 4 30 0
        timed snapshot 1 4 30 1
        timed snapshot38 1 4 38 1
        export INTERNVL_S1_NOISE=shared INTERNVL_TRAJECTORY_CONFIG="$src/scripts/eval/configs/nextdit_adaptive_prefix.json"
        timed integrated 1 4 30 1
        python -m scripts.eval.summarize_streams --input "$OUT/lat_test"/{baseline,vectorized,four,snapshot,snapshot38,integrated}.jsonl \
            --warmup 1 --output "$OUT/metrics/timing_test.json"
        ;;
    *) echo "Choose motion, memory, metrics, memory-metrics or timing" >&2; exit 2 ;;
esac
echo "$(date -Is) complete $1"
