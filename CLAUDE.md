# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

This is Exercise 8, Part 3 of the course AIX-B-23 (THD, WS 26/27): a teaching script that trains a small character-level GPT on Python files. `SPEC.md` is the brief and the source of truth. The student must be able to explain every line live, so clarity beats cleverness. Each part of `tiny_gpt.py` maps to a slide of the Session 9 lecture, "How an LLM Works Inside", using the printed slide numbers. `EXPLAINED.md` holds that mapping.

## Rules

- Keep all training and generation code in the single file `tiny_gpt.py`.
- Split the text contiguously, first 90 % train and last 10 % validation, and add a comment explaining why.
- Read `.py` files recursively and sort them by path so runs repeat.
- Use PyTorch and the standard library only. Attention is written by hand: no `nn.MultiheadAttention`, `F.scaled_dot_product_attention` or `nn.Transformer*`.
- Keep the slide-24 names in this order in `tiny_gpt.py`: `CharTokenizer`, `load_text`, `get_batch`, `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `TinyGPT`, `generate`, `estimate_loss`, `main`. The only extra top-level names are `PRESETS` and `parse_args`.
- Docstrings start with the lecture slide (`Slides 13-15: ...`), and tensor shapes are commented (`# (B, T, C)`).
- A trick that isn't in the lecture (custom weight init, gradient clipping, LR schedule, weight tying) is either left out or commented with the reason. All four are currently left out.
- `test_tiny_gpt.py` was written before the model. Never change a test to make it pass; fix the code.
- Every number in `README.md`, `RECORD.md` and `EXPLAINED.md` must come from real runs in `runs/`. Never invent or estimate one, and re-check them whenever the code or `runs/` change.
- The surprise section of `RECORD.md` is for the student to write.
- No git commit or push unless asked. Don't write the Part 2 answers (individual work). Don't touch the team's shop repo (shop-solution).

## Commands

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
pytest -q                                                        # 14 tests, about 2 s
pytest -q test_tiny_gpt.py::test_causal_mask_hides_the_future   # one test
STDLIB=$(python -c "import sysconfig; print(sysconfig.get_paths()['stdlib'])")
python tiny_gpt.py --data-dir "$STDLIB/asyncio" "$STDLIB/email" "$STDLIB/json"   # CPU preset, about 106 s on the M3 Max
python tiny_gpt.py --data-dir "$STDLIB/json" --max-iters 20 --eval-interval 10 --eval-iters 2   # quick smoke run
python tiny_gpt.py --load runs/baseline/model.pt --generate-only --temperature 1.5
bash run_experiments.sh                                          # all experiments into runs/, about 11 min on the M3 Max
```

No linter or formatter is configured.

## How it fits together

- **`main()` in `tiny_gpt.py`:**
  1. `parse_args` leaves model and training options as `None` and fills them from `PRESETS[--preset]`.
  2. Seeds are set.
  3. `--load` restores the vocabulary and overrides `n_layer`, `n_head`, `n_embd`, `block_size` and `dropout` from the checkpoint.
  4. `load_text` → `CharTokenizer` → the split → `TinyGPT`.
  5. A sample from the untrained model.
  6. The training loop. It evaluates when `step % eval_interval == 0` and at `max_iters`; `--log` writes the CSV at the end from `history`.
  7. A sample after training, then `--save`.
- **Checkpoint:** `{"model": state_dict, "chars": vocabulary list, "settings": vars(args)}`. It's read with `torch.load(weights_only=True)`, so every value in `args` must stay a plain type (str, int, float, bool, list, None).
- **`generate`** is a top-level function, not a `TinyGPT` method. It switches to eval mode under `no_grad`, restores the previous mode afterwards, and crops the context to `model.block_size`.
- **What the tests pin:**
  - `TinyGPT.forward` returns logits `(B, T, V)` even when it computes the loss.
  - `load_text` joins files with `"\n"`.
  - The CSV header is `step,train_loss,val_loss`.
  - `main(argv)` takes an argument list: an end-to-end test drives it with tiny settings through `--save`, then `--load --generate-only`.
- **`run_experiments.sh`:** its `train NAME [options]` helper writes `runs/NAME/stdout.txt` and `loss.csv`. `runs/baseline/model.pt` feeds the temperature samples. It uses `$PYTHON` (default `python`).

## Things that are easy to get wrong

- **Reproducing a run** needs the same machine, device *and* CPU thread count (`OMP_NUM_THREADS`). A different thread count changes the losses in the 4th decimal. `runs/cpu_first_run` and `runs/baseline` must stay identical, because they are the reproducibility evidence.
- **The default training text** comes from the local Python's stdlib. Python 3.14.6 gives 70 files, 970,463 characters and a vocabulary of 103. Another Python version gives different numbers.
- **On macOS, PyTorch uses Accelerate** (Apple's matrix unit), so timings here understate an ordinary laptop. `runs/timing_docker_4cores` is the 4-core Linux stand-in; its command is in `README.md`.
- **`--data-dir`** accepts several folders, and isn't needed with `--generate-only`.
- **numpy** is in `requirements.txt` only to silence PyTorch's import warning; the code doesn't use it.
