#!/usr/bin/env bash
# Run from the InternNav-RL repository in the existing project environment.
set -euo pipefail
if [[ $# != 1 && $# != 3 ]]; then
    echo "Usage: $0 DATASET_DIR [--submit-local http://127.0.0.1:8000/v1]" >&2
    exit 2
fi
data=$1
io=scripts.dataset_converters.risk_label_io
if [[ $# == 3 ]]; then
    [[ $2 == --submit-local ]] || { echo "Expected --submit-local" >&2; exit 2; }
    python -m "$io" submit-local --requests "$data/requests.jsonl" \
        --responses "$data/responses.jsonl" --base-url "$3"
fi
python -m "$io" import --pending "$data/bundle/pending.jsonl" --frames "$data/bundle/frames.jsonl" \
    --responses "$data/responses.jsonl" --output "$data/pseudo_labels.jsonl" --simple "$data/risks.json"
python -m scripts.dataset_converters.render_walk_risks --frames "$data/bundle/frames.jsonl" \
    --labels "$data/risks.json" --output "$data/risk_maps"
