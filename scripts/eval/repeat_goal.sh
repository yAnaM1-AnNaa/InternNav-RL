#!/usr/bin/env bash
# Run from the dataset directory with MODEL, R3 and PYTHONPATH set.
# Never silently refit on the five scenes reserved for confirmation.
set -euo pipefail
: "${MODEL:?set MODEL}" "${R3:?set R3}"
seed=${1:-314}
[[ "$seed" =~ ^[0-9]+$ ]] || exit 2
folder=$R3/fit_$seed
mkdir -p "$folder"
echo 'ea976016eb34e14b3dc32e7d51e10d93461eb90c1dd3db890340b77bd9a0b0b9  data/g2/train.jsonl' | sha256sum -c -
train() {
    local arm=$1
    shift
    [[ ! -e "$folder/$arm.pt" ]] || { echo "Existing $arm.pt, refusing overwrite" >&2; exit 1; }
    echo "$(date -Is) train $arm seed $seed"
    python -u -m scripts.train.train_goal_lora --model "$MODEL" --episodes data/g2/train.jsonl \
        --rank 8 --epochs 2 --lr 0.00005 --seed "$seed" --log-every 100 \
        --output "$folder/$arm.pt" "$@" > "$folder/$arm.log" 2>&1
    tail -2 "$folder/$arm.log"
    sha256sum "$folder/$arm.pt"
}
train plain
train paired --contrastive-routes data/r2 --min-displacement-m 2 --contrast-weight 0.25
opts=(--model "$MODEL" --adapter "$folder/plain.pt" --adapter "$folder/paired.pt"
      --vectorized-vision --batch-size 12 --seed 42)
for dataset in g2 g3; do
    echo "$(date -Is) evaluate $dataset"
    python -u -m scripts.eval.goal_diagnostics "${opts[@]}" --episodes "data/$dataset/test.jsonl" \
        --modes self_history --output "$folder/$dataset/predictions.jsonl" > "$folder/$dataset.log" 2>&1
    test -s "$folder/$dataset/summary.json"
    python -u -m scripts.eval.goal_interventions "${opts[@]}" --episodes "data/$dataset/test.jsonl" \
        --routes data/r2 --output "$folder/${dataset}_intervention/predictions.jsonl" \
        > "$folder/${dataset}_intervention.log" 2>&1
    test -s "$folder/${dataset}_intervention/summary.json"
done
echo "$(date -Is) DONE"
