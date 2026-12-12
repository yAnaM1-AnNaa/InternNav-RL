#!/usr/bin/env bash
# Replay the extra scenes only, using frozen models, after the primary comparison.
set -euo pipefail
: "${MODEL:?Set the checkpoint path}" "${OUT:?Set the previous experiment directory}"
src=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" INTERNVL_ATTN_IMPLEMENTATION=sdpa
export INTERNVL_S1_FAST_PATH=1 INTERNVL_S1_CUDA_GRAPH=1 INTERNVL_S1_RGB_GRAPH=1
export INTERNVL_VECTORIZED_VISION=1 INTERNVL_QUERY_ORDER=prefill
unset INTERNVL_S1_NOISE INTERNVL_PLANNING_MEMORY_ADAPTER INTERNVL_TRAJECTORY_CONFIG
unset INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE INTERNVL_MEMORY_ISOLATE INTERNVL_MEMORY_GAIN
unset INTERNVL_S1_EULER_STEPS INTERNVL_SNAPSHOT_HISTORY INTERNVL_VISUAL_HISTORY_MODE
check="$OUT/independent"
mkdir -p "$check"
record() {
    local dest=$1 steps=$2 noise=$3 splitfile=$4
    echo "$(date -Is) start $dest"
    mkdir -p "$dest"
    INTERNVL_S1_EULER_STEPS="$steps" INTERNVL_S1_NOISE="$noise" \
      python -u -m scripts.eval.record_irostraj --routes data/r2 --model "$MODEL" \
      --split test --splits "$splitfile" --limit-per-scene 6 --plan-stride 6 --sensor-stride 1 \
      --orders prefill --seed 314 --output "$dest" --resume > "$dest/record.log" 2>&1
}
report() {
    local folder=$1 name=$2
    shift 2
    python -m scripts.eval.paired_prefix --a "$folder/t10/prefill" --b "$folder/t4s/prefill" \
      --output "$folder/joint_$name.json" "$@" >/dev/null
    python -m scripts.eval.trajectory_lag --a "$folder/t10/prefill" --b "$folder/t4s/prefill" \
      --output "$folder/turn_$name.json" "$@" >/dev/null
}
case "${1:-}" in
    prepare)
        python - "$src/docs/dualvln/data_audit.json" "$check/splits.json" <<'PY'
import json, sys
from pathlib import Path
source = json.loads(Path(sys.argv[1]).read_text())['splits']
reserved = source['train']['missing_scenes']
chosen = [s for s in sorted(reserved) if Path('data/r2', s, 'manifest.jsonl').is_file()]
seen = {s for split in source.values() for s in split['scenes']}
if len(chosen) < 3 or seen.intersection(chosen):
    raise SystemExit('Need at least three fully reserved scenes')
path = Path(sys.argv[2])
plan = dict(train=[], dev=[], test=chosen, calibration=[])
if path.exists() and json.loads(path.read_text()) != plan:
    raise SystemExit('Do not change the frozen confirmation split')
path.write_text(json.dumps(plan, indent=2))
print('Additional scenes:', chosen)
PY
        python -m scripts.dataset_converters.iros_decisions --routes data/r2 \
          --episodes data/iros/train.json.gz --fgr2r data/iros/FGR2R_train.json \
          --connectivity data/iros/connectivity --splits "$check/splits.json" --output data/g3
        ;;
    motion)
        record "$check/t10" 10 independent "$check/splits.json"
        record "$check/t4s" 4 shared "$check/splits.json"
        ;;
    report)
        report "$check" original
        report "$check" limited --bearing-limit-deg 1
        ;;
    goal)
        opts=(--episodes data/g3/test.jsonl --model "$MODEL" --adapter "$OUT/goal1.pt"
              --adapter "$OUT/goal_pair.pt" --batch-size 12 --vectorized-vision --seed 42)
        python -u -m scripts.eval.goal_interventions "${opts[@]}" --routes data/r2 \
          --output "$check/gint/predictions.jsonl" >"$check/gint.log" 2>&1
        python -u -m scripts.eval.goal_diagnostics "${opts[@]}" --modes self_history \
          --output "$check/gdtest/predictions.jsonl" >"$check/gdtest.log" 2>&1
        ;;
    reseed)
        splitfile="$src/scripts/eval/configs/iros_scene_split.json"
        record "$OUT/seed314/t10" 10 independent "$splitfile"
        record "$OUT/seed314/t4s" 4 shared "$splitfile"
        report "$OUT/seed314" original
        ;;
    *) echo "Select prepare, motion, report, goal or reseed" >&2; exit 2 ;;
esac
echo "$(date -Is) complete $1"
