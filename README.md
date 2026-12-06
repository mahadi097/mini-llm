# tiny_gpt: a mini character-level GPT (Exercise 8, Part 3)

`tiny_gpt.py` is one file that trains a small character-level GPT on Python source code and generates text from a prompt. Its structure follows Session 9, "How an LLM Works Inside". `EXPLAINED.md` maps every part of it to its slide.

| File | What it is |
|---|---|
| `tiny_gpt.py` | tokenizer, data, model, training and generation (PyTorch + standard library only) |
| `test_tiny_gpt.py` | 14 pytest tests that run in about 2 seconds |
| `run_experiments.sh` | the three experiments; writes to `runs/` |
| `runs/` | the outputs of the real runs reported in `RECORD.md` |
| `RECORD.md` | the one-page record for iLearn |
| `EXPLAINED.md` | a walkthrough of every part, with likely questions |
| `requirements.txt` | torch, pytest, numpy (see the setup notes) |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.14.6, torch 2.15.0, pytest 9.2.0 and numpy 2.5.5 on macOS (Apple M3 Max). The code needs Python 3.10 or newer. numpy is not used by our code, but without it `import torch` prints a "Failed to initialize NumPy" warning at the start of every run.

## The training text

The default text is three packages of this machine's Python standard library. To find the folder:

```bash
STDLIB=$(python -c "import sysconfig; print(sysconfig.get_paths()['stdlib'])")
```

On the machine used for `runs/`, that is `/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14`. The exact folders used:

- `$STDLIB/asyncio` (35 files)
- `$STDLIB/email` (29 files)
- `$STDLIB/json` (6 files)

Together they hold 70 `.py` files and 970,463 characters with 103 distinct characters. That is under the 1,000,000 `--max-chars` cap, so nothing is cut. Another Python version has slightly different files, so its numbers will differ a little.

## Run the CPU preset

```bash
python tiny_gpt.py --data-dir "$STDLIB/asyncio" "$STDLIB/email" "$STDLIB/json"
```

It prints the settings, device, data, vocabulary, split sizes and parameter count (826,471). Then a sample from the untrained model, the train and val loss every 250 steps, a sample after 2,000 steps, and the time.

### Measured runtime

| Where | CPU threads | Training | Total |
|---|---|---|---|
| Apple M3 Max, macOS, native | 12 (PyTorch default) | 104.4 s | 106.2 s |
| Same Mac, Linux container (Docker), 4 cores | 4 | 139.6 s | 141.9 s |

Both rows are real runs of the command above with seed 1337 (`runs/cpu_first_run`, `runs/timing_docker_4cores`). **Neither machine is the brief's Intel i5:**
- On macOS, PyTorch runs matrix multiplications on Apple's matrix unit (its BLAS is Apple Accelerate).
- In the Linux container it can't use that unit, and it has only 4 cores, so the container is a rough stand-in for a 4-core laptop.
- An ordinary laptop may still be slower than both.

Both runs stay well under the brief's 5-minute target. The container needed 34 % more time than the native run, not several times more. A step of this small model is mostly many small operations, not one big matrix multiplication. For comparison, the lecture's run of the same model size took 117 s on 2 cores (slide 26).

**Threads:** on this Mac, 4 threads were fastest. 200 steps took 7.3 s with 4 threads and 9.9 s with 12. To choose the thread count: `OMP_NUM_THREADS=4 python tiny_gpt.py ...`. A different thread count changes the losses in the 4th decimal.

### Other ways to run it

```bash
# keep the model and write the losses to a CSV
python tiny_gpt.py --data-dir "$STDLIB/json" --save model.pt --log loss.csv
# generate only, from a saved model (no --data-dir needed)
python tiny_gpt.py --load runs/baseline/model.pt --generate-only --prompt "class " --temperature 1.0
# the larger preset for a GPU such as the A5000 (10,818,151 parameters)
python tiny_gpt.py --data-dir "$STDLIB/asyncio" "$STDLIB/email" "$STDLIB/json" --preset gpu --device cuda
# TypeScript from our ERP instead of Python
python tiny_gpt.py --data-dir path/to/erp/src --ext .ts
```

Every option of the brief exists. `python tiny_gpt.py --help` lists them. A preset can be overridden one value at a time, for example `--preset cpu --n-layer 6`.

## Tests

```bash
pytest -q
```

There are 14 tests and they take about 2 seconds. They were written before the model and haven't been changed since. They cover:
- tokenizer round-trip, and `return x` giving 8 tokens
- logits shape (B, T, vocab_size) and a scalar loss
- untrained loss within 0.3 of ln(vocab_size)
- the causal mask
- `generate` length and same seed, same output
- temperature ≤ 0 rejected

Plus extras: `load_text` sorting and caps, `get_batch` shifting, and an end-to-end save/load/generate run.

## Experiments

```bash
bash run_experiments.sh        # with the venv active
```

| Run folder | What |
|---|---|
| `runs/baseline/` | the CPU preset, saved as `model.pt` (3.6 MB). It is also the middle model size. |
| `runs/temperature/` | `sample_T0.3.txt`, `sample_T0.8.txt`, `sample_T1.5.txt`: all from `baseline/model.pt` with seed 1337 |
| `runs/size_small/`, `runs/size_large/` | 2 blocks with n_embd 64, and 6 blocks with n_embd 192 (32 numbers per head in all sizes) |
| `runs/overfit/` | only 100,000 characters, but 5,000 steps |

Each run folder has `stdout.txt` (settings, losses, samples) and `loss.csv`. On the M3 Max, the whole script took 10 min 45 s. Two more folders aren't produced by the script:
- `runs/cpu_first_run/` is the first CPU preset run. It is identical to `baseline` apart from the times, which serves as the reproducibility check.
- `runs/timing_docker_4cores/` is the container timing run.

The container timing run, from this folder. Docker Desktop doesn't share `/Library` by default, so the three packages are copied first. The original run used a different temporary folder; the command is otherwise the same.

```bash
mkdir -p /tmp/tiny_gpt_data
rsync -a --exclude __pycache__ "$STDLIB/asyncio" "$STDLIB/email" "$STDLIB/json" /tmp/tiny_gpt_data/
docker run --rm --cpuset-cpus 0-3 -e OMP_NUM_THREADS=4 -e PYTHONUNBUFFERED=1 \
  -v "$PWD:/work:ro" -v /tmp/tiny_gpt_data:/data:ro -v "$PWD/runs/timing_docker_4cores:/out" \
  python:3.14-slim bash -c '
    pip install --quiet --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch &&
    pip install --quiet --root-user-action=ignore numpy &&
    cd /work &&
    python tiny_gpt.py --data-dir /data/asyncio /data/email /data/json --log /out/loss.csv | tee /out/stdout.txt'
```

## Reproducibility

`--seed` (default 1337) seeds Python's `random` and `torch`, which drive the weights, batches, dropout and sampling. On the same machine, with the same device and the same thread count, a run repeats exactly. `runs/cpu_first_run` and `runs/baseline` have identical loss CSVs and samples. The container run uses Linux's math libraries, so it starts with the same step-0 losses but ends at train 1.0877 and val 1.6278 instead of 1.0886 and 1.6276.
