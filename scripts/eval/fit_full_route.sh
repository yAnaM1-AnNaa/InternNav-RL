#!/usr/bin/env bash
# Run from the directory containing data/g2, data/r2 and data/n1.
set -euo pipefail
: "${MODEL:?set MODEL}" "${R3:?set R3}"
mkdir -p "$R3"
[[ ! -e "$R3/full.pt" ]] || { echo "Refusing to replace full.pt" >&2; exit 1; }
echo 'f34d0c26553bd4a4bac5430e49fb068dd92dc29f726a161d8b0fdf8243666d62  data/g2/train.full.jsonl' | sha256sum -c -
echo 'd173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8  data/n1/val_unseen.json.gz' | sha256sum -c -
python - <<'PY'
import gzip
import json
from pathlib import Path
unseen = {Path(r['scene_id']).parent.name for r in json.load(gzip.open('data/n1/val_unseen.json.gz'))['episodes']}
audited = json.load(open('data/g2/audit.json'))['splits']
seen = set()
for key in ('train', 'dev', 'test'):
    rows = list(map(json.loads, open(f'data/g2/{key}.full.jsonl')))
    scenes = {r['scene_id'] for r in rows}
    if not scenes or scenes != set(audited[key]['scenes']) or scenes & (seen|unseen):
        raise ValueError(f'Unexpected scene mix in {key}')
    seen |= scenes
    print(key, len(scenes), len(rows), sum(len(r['steps']) for r in rows))
PY
python -u -m scripts.train.train_goal_lora --model "$MODEL" --episodes data/g2/train.full.jsonl \
    --rank 8 --epochs 2 --lr 0.00005 --seed 42 --log-every 100 --output "$R3/full.pt"
sha256sum "$R3/full.pt"
