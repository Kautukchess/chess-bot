#!/bin/bash
# sweep.sh - train several runs one after another (Mac or Linux), then print each test score.
# Usage from the project root:  chess-bot/sweep.sh "e --epochs 2 --lr 1e-4" "f --epochs 3 --smooth 0.1"
# Each argument is a run name followed by options for maia_finetune.py. Logs go to results/run_<name>.log.
cd "$(dirname "$0")/.."
run() {
  name=$1; shift
  .venv/bin/python -u chess-bot/maia_finetune.py --data data/train/positions.csv --save-root models/maia2_original \
    --out models/run_$name.pt "$@" > results/run_$name.log 2>&1
  python3 - "$name" <<'PY'
import json, sys
n = sys.argv[1]
r = json.load(open(f"models/run_{n}_results.json"))
t = r["finetuned_test"]
print(f"{n}: test top1 {t['all']['top1']} top3 {t['all']['top3']} | top3 open {t['opening']['top3']} mid {t['middlegame']['top3']} end {t['endgame']['top3']} | best epoch {r['best_epoch']} val top3 {r['best_val']['all']['top3']}")
PY
}
for spec in "$@"; do eval "run $spec"; done
