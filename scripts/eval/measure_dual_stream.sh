#!/usr/bin/env bash
# Match seven-second camera windows and reset the episode-local caches each time.
set -euo pipefail
: "${MODEL:?set MODEL}" "${OUT:?set OUT}" "${R3:?set R3}"
src=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" INTERNVL_ATTN_IMPLEMENTATION=sdpa
export INTERNVL_S1_RGB_GRAPH=1 INTERNVL_S1_CUDA_GRAPH=1 INTERNVL_S1_FAST_PATH=1
export INTERNVL_SNAPSHOT_HISTORY=1 INTERNVL_S1_NOISE=shared INTERNVL_S1_EULER_STEPS=4
export INTERNVL_GOAL_MODE=direct INTERNVL_VECTORIZED_VISION=1
unset INTERNVL_GOAL_MODEL INTERNVL_GOAL_OUTLINE INTERNVL_GOAL_BOUNDARIES INTERNVL_GOAL_LORA INTERNVL_VERIFY_GOAL_DONE
unset INTERNVL_PLANNING_MEMORY_ADAPTER INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE INTERNVL_ANSWER_CACHE
unset INTERNVL_MEMORY_GAIN INTERNVL_MEMORY_ISOLATE
unset INTERNVL_S2_MAX_AGE_MS INTERNVL_S2_MAX_AGE_TICKS
episodes="$OUT/timing/test_warm.jsonl"
[[ $(wc -l < "$episodes") -eq 15 ]]
target="$R3/timing"
mkdir -p "$target"
run() {
    local name=$1 cache=$2 bank=$3 prefix=$4 order=${5:-prefill}
    echo "$(date -Is) start $name"
    test ! -e "$target/$name.jsonl"
    INTERNVL_PREPROCESS_CACHE=$cache INTERNVL_VISUAL_HISTORY_MODE=$bank INTERNVL_QUERY_ORDER=$order \
        INTERNVL_TRAJECTORY_CONFIG="$src/scripts/eval/configs/$prefix.json" \
        python -u -m scripts.eval.probe_goal_stream --model "$MODEL" --episodes "$episodes" \
        --output "$target/$name.partial" --duration-s 7 --max-poll-hz 30 --replay-rgb \
        --seed 42 > "$target/$name.log" 2>&1
    [[ $(wc -l < "$target/$name.partial") -eq 15 ]]
    mv "$target/$name.partial" "$target/$name.jsonl"
}
run original 0 bounded nextdit_adaptive_prefix
run cached 1 bounded nextdit_adaptive_prefix
run memory 1 coverage nextdit_adaptive_prefix
run combined 1 coverage nextdit_preserve_turn
run block 1 coverage nextdit_preserve_block
run start_block 1 coverage_start nextdit_preserve_block
run answer 1 bounded nextdit_adaptive_prefix answer_first
run answer_block 1 coverage_start nextdit_preserve_block answer_first
run handoff 1 coverage_start nextdit_handoff answer_first
python -m scripts.eval.summarize_streams \
    --input "$target"/{original,cached,memory,combined,block,start_block,answer,answer_block,handoff}.jsonl \
    --warmup 1 --output "$target/summary.json"
echo "$(date -Is) DONE"
