# Brief for Claude Code: Exercise 8, Part 3 — train a mini LLM

Course: AIX-B-23 Agent-Based Software Development (THD, WS 26/27), Exercise 8 "Finish the ERP, Look Inside an LLM", Part 3.
Due: Tue 8 Dec 2026, 00:00 (upload in iLearn). One script per team; I must be able to run it live and explain every line.

## Goal

Build `tiny_gpt.py`: one Python file that trains a small character-level GPT on a folder of `.py` files and generates text from a prompt. It must follow the structure of the Session 9 lecture ("How an LLM Works Inside") so I can map every part of the code to a slide. Clarity beats cleverness: this is a teaching script, not a production model.

## Hard requirements (from the task sheet)

1. Reads a folder of `.py` files as training text (recursive, files sorted by path so runs repeat).
2. Character tokenizer: vocabulary = sorted set of characters in the training text; a character's id is its position.
3. Train/validation split, 90 % / 10 %. Split the text contiguously (first 90 % train, last 10 % val), not by random characters, and explain why in a comment.
4. Implements the lecture parts: token embeddings + learned position embeddings, self-attention with a causal mask, several heads, transformer blocks (attention + feed-forward, residual connections, layer norm), output head.
5. Prints training and validation loss at regular intervals (averaged over several batches).
6. Generates text from a prompt with an adjustable temperature.
7. Fixed random seed, so a run can be repeated (same machine, same device).
8. Runs on a laptop CPU in a few minutes with the small preset (target: under 5 minutes on an ordinary laptop, e.g. Intel i5 / 16 GB). A larger preset may exist for a GPU (A5000).

## Design rules

- Python 3.10+, PyTorch and the standard library only. No Hugging Face, no `nn.MultiheadAttention`, no `F.scaled_dot_product_attention`, no `nn.Transformer*`. Write attention by hand (query, key, value, dot product, scale by 1/√head_size, causal mask, softmax, weighted sum of values) so every step is visible.
- Use these names, matching lecture slide 24, in this order in the file:
  `CharTokenizer`, `load_text`, `get_batch`, `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `TinyGPT` (with `forward` returning logits and loss), `generate`, `estimate_loss`, `main`.
- Block layout as on slide 18 (pre-norm): `x = x + attn(norm1(x))`, then `x = x + ffwd(norm2(x))`. Feed-forward = Linear(n_embd → 4·n_embd) → ReLU or GELU → Linear back → dropout.
- Loss: cross-entropy on the next character (targets = inputs shifted by one). At startup, print `ln(vocab_size)` next to the step-0 loss, so the "blind guessing" baseline from slide 21 is visible.
- Generation: crop the context to `block_size`, take the logits of the last position, divide by temperature, softmax, sample with `torch.multinomial`, append, repeat. Reject temperature ≤ 0 with a clear error.
- Comments: a short comment on every non-obvious line, plus a header comment per class saying which lecture slide it corresponds to and what it does in one or two sentences. Comment shapes of tensors, e.g. `# (B, T, C)`.
- No silent magic: any trick not in the lecture (weight init, gradient clipping, learning-rate schedule, weight tying) is either left out or gets a comment explaining why it's there.

## Command-line interface

```
python tiny_gpt.py --data-dir PATH [options]
```

| Option | Meaning | Default |
|---|---|---|
| `--data-dir` | folder with training files | required |
| `--ext` | file extension(s) to read, comma-separated (lets us also try `.ts` from our ERP code) | `.py` |
| `--max-chars` | cap on training text size, to keep CPU runs short | 1,000,000 |
| `--preset` | `cpu` or `gpu` | `cpu` |
| `--n-layer`, `--n-head`, `--n-embd`, `--block-size`, `--batch-size`, `--max-iters`, `--eval-interval`, `--eval-iters`, `--lr`, `--dropout` | override the preset | from preset |
| `--seed` | random seed (Python `random` and `torch`) | 1337 |
| `--device` | `cpu`, `cuda`, `mps` or `auto` | `cpu` |
| `--prompt` | prompt for generation | `def ` |
| `--temperature` | sampling temperature | 0.8 |
| `--max-new-tokens` | characters to generate | 300 |
| `--save` / `--load` | save or load a checkpoint (weights, vocabulary, settings) | off |
| `--generate-only` | skip training, load a checkpoint and generate (needs `--load`) | off |
| `--log` | write a CSV of step, train loss, val loss | off |

Presets (tune the CPU preset so it meets the time limit, and write the measured time in the README):
- `cpu`: about n_layer 4, n_head 4, n_embd 128, block_size 128, batch_size 32, max_iters 2000, eval_interval 250, dropout 0.1 (the lecture's CPU run had 825,443 parameters and reached a loss of about 1.44 after 2,000 steps in 117 s on 2 cores).
- `gpu`: about n_layer 6, n_head 6, n_embd 384, block_size 256, batch_size 64, max_iters 5000, dropout 0.2.

## What a run prints

1. Settings, device, number of files and characters read, vocabulary size, train/val sizes, number of parameters.
2. A sample generated **before training** (step 0) from the prompt.
3. Every `eval_interval` steps: `step N | train loss X | val loss Y | elapsed s`.
4. A sample generated **after training**, plus the total time.

## Tests

Write `test_tiny_gpt.py` (pytest) **before** finishing the model, then do not change the tests to make them pass:
- tokenizer round-trip: `decode(encode(s)) == s`; `return x` encodes to 8 tokens.
- `TinyGPT.forward` returns logits of shape (B, T, vocab_size) and a scalar loss.
- loss of an untrained model is close to `ln(vocab_size)` (within ~0.3).
- causal mask works: changing a token at position t does not change the logits at positions < t.
- `generate` returns `prompt length + max_new_tokens` tokens; the same seed gives the same output.
- temperature ≤ 0 raises an error.

Tests must run in seconds on CPU (use a tiny config).

## Experiments (the sheet asks for at least two; do these three)

Put a script `run_experiments.sh` (or `experiments.py`) that runs them and saves each run's output under `runs/<name>/` (stdout log + loss CSV + samples):
1. **Temperature:** train once with the CPU preset and `--save`, then generate with temperature 0.3, 0.8 and 1.5 from the same checkpoint and seed.
2. **Model size:** CPU preset vs. a smaller (e.g. 2 blocks, n_embd 64) and a larger setting (e.g. 6 blocks, n_embd 192); compare parameter count, time, and final train/val loss.
3. **Overfitting:** small training text (e.g. `--max-chars 100000`) and many more steps, to watch the validation loss stop falling or rise while the training loss keeps falling.

Default training text: a part of the Python standard library on this machine (find the path with `python -c "import sysconfig; print(sysconfig.get_paths()['stdlib'])"`, e.g. the `json`, `email`, `http` and `asyncio` packages). Write the exact folders used into the README.

## Deliverables in this folder

- `tiny_gpt.py`
- `test_tiny_gpt.py`
- `run_experiments.sh` (or `experiments.py`) and the `runs/` outputs
- `requirements.txt` (torch, pytest)
- `README.md`: setup (venv, install), how to run the CPU preset, the tests and the experiments; the measured runtime
- `RECORD.md`: the one-page record for iLearn, filled in **only with numbers from real runs** (never invent or estimate a number): settings and parameter count; train and val loss at start, middle and end; one sample at the start and one at the end; observations from each experiment; one surprise (leave a clearly marked spot for me to write the surprise in my own words)
- `EXPLAINED.md`: a walkthrough for me to prepare for being asked about any line. Go through the file top to bottom; for each class/function: what it does, the tensor shapes in and out, which lecture slide it matches, and one likely question from Prof. Jehle with a short answer. Include a worked example of one attention head on a tiny input.

## Out of scope

- Part 2 of the exercise (the written answers) is individual work. Don't write those answers.
- No changes to our team's shop repo (shop-solution). This lives in its own folder.
- No git commit or push unless I ask.

## How to work

1. Read this brief, then show me a short plan (files, steps, preset numbers) before writing code.
2. Write the tests, then the script, then run the tests.
3. Run the CPU preset once and report the real runtime and losses; adjust the preset if it takes more than 5 minutes.
4. Run the experiments, then write RECORD.md and EXPLAINED.md from the real outputs.
5. Ask before installing anything system-wide; use a virtual environment.
6. At the end, list anything that deviates from this brief and why.
