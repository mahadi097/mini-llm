#!/usr/bin/env bash
# Runs the three experiments from the brief. Each run's output goes to runs/<name>/:
#   stdout.txt   settings, the losses every eval_interval steps, samples before/after
#   loss.csv     step, train loss, val loss
# Usage, inside the activated venv:   bash run_experiments.sh
# (or without activating it:          PYTHON=.venv/bin/python bash run_experiments.sh)
set -euo pipefail
cd "$(dirname "$0")"          # work in this folder, wherever the script is called from
PY=${PYTHON:-python}          # the venv's python when the venv is active
export PYTHONUNBUFFERED=1     # print every line at once, so tee shows the progress

# Default training text: three packages from this Python's standard library.
STDLIB=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['stdlib'])")
DATA=("$STDLIB/asyncio" "$STDLIB/email" "$STDLIB/json")

train() {  # train NAME [options...]: one training run, output in runs/NAME/
  local name=$1
  shift
  mkdir -p "runs/$name"
  echo "=== $name ==="
  "$PY" tiny_gpt.py --data-dir "${DATA[@]}" --log "runs/$name/loss.csv" "$@" \
    | tee "runs/$name/stdout.txt"
}

# 1. Temperature: train once with the CPU preset and keep the model, then sample
#    from that same checkpoint with the same seed at three temperatures.
train baseline --save runs/baseline/model.pt
mkdir -p runs/temperature
for t in 0.3 0.8 1.5; do
  echo "=== temperature $t ==="
  "$PY" tiny_gpt.py --load runs/baseline/model.pt --generate-only --seed 1337 \
    --temperature "$t" | tee "runs/temperature/sample_T$t.txt"
done

# 2. Model size: a smaller and a larger model than the CPU preset (= baseline above).
#    Each head keeps 32 numbers (n_embd / n_head), so only depth and width change.
train size_small --n-layer 2 --n-embd 64 --n-head 2
train size_large --n-layer 6 --n-embd 192 --n-head 6

# 3. Overfitting: only the first 100,000 characters, and 2.5 times as many steps.
train overfit --max-chars 100000 --max-iters 5000
