"""tiny_gpt.py: a small character-level GPT, trained on a folder of Python files.

A teaching script for Session 9, "How an LLM Works Inside". Every part matches a
slide (printed slide numbers). Slide 24 lists the parts in the order used here:
CharTokenizer, load_text, get_batch, Head, MultiHeadAttention, FeedForward, Block,
TinyGPT, generate, estimate_loss, main.

Usage:
    python tiny_gpt.py --data-dir FOLDER [FOLDER ...]          # train with the CPU preset
    python tiny_gpt.py --data-dir FOLDER --save model.pt       # ... and keep the model
    python tiny_gpt.py --load model.pt --generate-only --temperature 1.5
    python tiny_gpt.py --help                                  # every option
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# Model and training settings. --preset picks one; any --option overrides a value.
PRESETS = {
    # cpu: the lecture's CPU run (slides 24-26): 4 blocks, 128 numbers per token, context 64.
    "cpu": dict(n_layer=4, n_head=4, n_embd=128, block_size=64, batch_size=32,
                max_iters=2000, eval_interval=250, eval_iters=50, lr=1e-3, dropout=0.1),
    # gpu: about 10.8 million parameters, for a GPU such as an A5000.
    "gpu": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, batch_size=64,
                max_iters=5000, eval_interval=500, eval_iters=200, lr=3e-4, dropout=0.2),
}


class CharTokenizer:
    """Slides 4-5: characters <-> numbers. The vocabulary is every distinct character
    of the training text, sorted; a character's id is its position in that list."""

    def __init__(self, text):
        self.chars = sorted(set(text))                          # e.g. ['\n', ' ', '!', '"', ...]
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # character -> id
        self.vocab_size = len(self.chars)

    def encode(self, s):
        unknown = sorted(set(s) - set(self.stoi))
        if unknown:  # e.g. a prompt character that never occurs in the training text
            raise ValueError(f"characters {unknown} are not in the vocabulary")
        return [self.stoi[ch] for ch in s]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)  # id -> character is a list lookup


def load_text(data_dirs, exts, max_chars):
    """Slide 5: the training text. Reads every file ending in one of `exts` below the
    folders, sorted by path (so every run reads the same text in the same order),
    joins them with a newline and keeps the first `max_chars` characters."""
    files = sorted({p for d in data_dirs for ext in exts for p in Path(d).rglob("*" + ext)
                    if p.is_file()})                       # a set, so no file is read twice
    texts, used = [], []
    for path in files:
        try:
            texts.append(path.read_text(encoding="utf-8"))
            used.append(path)
        except UnicodeDecodeError:  # not UTF-8 text: say so instead of hiding it
            print(f"warning: skipped {path} (not UTF-8)")
    if not texts:
        raise SystemExit(f"no files ending in {exts} found in {data_dirs}")
    return "\n".join(texts)[:max_chars], used


def get_batch(data, block_size, batch_size, device):
    """Slide 24: picks `batch_size` random windows of `block_size` characters.
    The target of each character is the character after it (shifted by one)."""
    starts = torch.randint(len(data) - block_size, (batch_size,))      # random window starts
    x = torch.stack([data[i:i + block_size] for i in starts])          # (B, T) inputs
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])  # (B, T) targets
    return x.to(device), y.to(device)


class Head(nn.Module):
    """Slides 13-15: one head of causal self-attention. Each token makes a query (what
    am I looking for?), a key (what do I offer?) and a value (what do I pass on?);
    it mixes the values of itself and the earlier tokens, weighted by query-key match."""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # C -> hs numbers, learned
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Slide 15: lower-triangular ones, row t is 1 up to column t (what token t may see).
        # A buffer moves to the device with the model and is saved with it, but is not trained.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                # x: (B, T, C)
        T = x.shape[1]
        q = self.query(x)                # (B, T, hs)
        k = self.key(x)                  # (B, T, hs)
        v = self.value(x)                # (B, T, hs)
        # Slide 14: dot product of every query with every key = one score per token pair.
        # Scaling by 1/sqrt(head_size) keeps scores from growing with head_size; large
        # scores would make softmax put almost all weight on a single token.
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B,T,hs) @ (B,hs,T) -> (B, T, T)
        # Slide 15: causal mask. -inf above the diagonal: no token sees the tokens after it.
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)     # each row sums to 1; exp(-inf) = 0 for masked pairs
        wei = self.dropout(wei)          # training only: randomly drop some attention weights
        return wei @ v                   # (B, T, T) @ (B, T, hs) -> (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Slide 15: several heads run in parallel, so each can learn a different relation
    (the matching bracket, the indentation above, ...). Their results are joined and
    combined by a linear layer."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head     # e.g. 128 / 4 = 32 numbers per head
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout)
                                    for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)  # combines what the heads found
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                     # x: (B, T, C)
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # n_head x (B, T, hs) -> (B, T, C)
        return self.dropout(self.proj(out))                   # (B, T, C)


class FeedForward(nn.Module):
    """Slide 18: after attention (the meeting), each token's vector is processed on
    its own (thinking alone): widen to 4 * n_embd, ReLU, project back."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # (B, T, C) -> (B, T, 4C)
            nn.ReLU(),                      # max(0, x); GPT-2 uses GELU, a smooth variant
            nn.Linear(4 * n_embd, n_embd),  # (B, T, 4C) -> (B, T, C)
            nn.Dropout(dropout),
        )

    def forward(self, x):                   # x: (B, T, C)
        return self.net(x)                  # (B, T, C)


class Block(nn.Module):
    """Slide 18: one transformer block, pre-norm. Normalise, attend, add the result to
    x (residual: add, don't replace); then normalise, feed-forward, add again."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(n_embd)  # rescales each token vector to mean 0, variance 1
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.norm2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):                  # x: (B, T, C)
        x = x + self.attn(self.norm1(x))   # tokens exchange information
        x = x + self.ffwd(self.norm2(x))   # each token thinks alone
        return x                           # (B, T, C): same shape, so blocks can be stacked


class TinyGPT(nn.Module):
    """Slides 7-8, 17 and 21: the whole model, one pass. Token ids pick embedding rows,
    a learned position vector is added, N blocks follow, then a final norm and the
    output head with one score (logit) per vocabulary character. Given targets, it
    also returns the loss: cross-entropy, the mean of -ln p(true next character)."""

    def __init__(self, vocab_size, n_layer, n_head, n_embd, block_size, dropout):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.block_size = block_size                                # the longest context it knows
        self.token_embedding = nn.Embedding(vocab_size, n_embd)     # slide 7: a row per character
        self.position_embedding = nn.Embedding(block_size, n_embd)  # slide 8: a row per position
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout)
                                      for _ in range(n_layer)])
        self.norm_f = nn.LayerNorm(n_embd)                          # final normalisation
        self.lm_head = nn.Linear(n_embd, vocab_size)                # output head

    def forward(self, idx, targets=None):  # idx, targets: (B, T) token ids
        B, T = idx.shape
        tok = self.token_embedding(idx)                                     # (B, T, C)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T, C)
        x = tok + pos                      # (B, T, C); the same positions for every sequence
        x = self.blocks(x)                 # (B, T, C)
        logits = self.lm_head(self.norm_f(x))  # (B, T, vocab_size)
        if targets is None:                # generating: there is no true next character
            return logits, None
        # cross_entropy wants one row per prediction: (B*T, V) scores, (B*T,) true ids
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss


@torch.no_grad()  # sampling needs no gradients: faster and uses less memory
def generate(model, idx, max_new_tokens, temperature=1.0):
    """Slides 17 and 25: predict, sample with temperature, append, repeat.
    idx: (B, T) prompt ids; returns (B, T + max_new_tokens). Temperature below 1
    sharpens the probabilities (safer, more repetitive), above 1 flattens them."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    was_training = model.training
    model.eval()                                       # dropout off while sampling
    for _ in range(max_new_tokens):
        context = idx[:, -model.block_size:]           # (B, <= block_size): crop the context
        logits, _ = model(context)                     # (B, T, V)
        logits = logits[:, -1, :] / temperature        # (B, V): scores for the next character
        probs = F.softmax(logits, dim=-1)              # (B, V): probabilities, sum to 1
        next_id = torch.multinomial(probs, num_samples=1)  # (B, 1): draw one character
        idx = torch.cat([idx, next_id], dim=1)         # (B, T + 1): append and repeat
    model.train(was_training)                          # back to the mode we found
    return idx


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, eval_iters, device):
    """Slides 21-22: mean loss over `eval_iters` random batches for each split
    (train and val). One batch is noisy; the mean of several is a steadier number."""
    model.eval()                           # dropout off for the measurement
    means = {}
    for name, data in splits.items():      # splits = {"train": ids, "val": ids}
        total = 0.0
        for _ in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            total += loss.item()
        means[name] = total / eval_iters
    model.train()                          # back to training mode
    return means


def parse_args(argv=None):
    """The command line. Model and training options default to None, which means
    "take the value from the preset"."""
    p = argparse.ArgumentParser(description="Train a tiny character-level GPT on code.")
    p.add_argument("--data-dir", nargs="+", help="folder(s) with training files")
    p.add_argument("--ext", default=".py", help="file extension(s), comma-separated")
    p.add_argument("--max-chars", type=int, default=1_000_000, help="cap on training text")
    p.add_argument("--preset", choices=list(PRESETS), default="cpu")
    p.add_argument("--n-layer", type=int, help="transformer blocks")
    p.add_argument("--n-head", type=int, help="attention heads per block")
    p.add_argument("--n-embd", type=int, help="numbers per token vector")
    p.add_argument("--block-size", type=int, help="context length in characters")
    p.add_argument("--batch-size", type=int, help="windows per training step")
    p.add_argument("--max-iters", type=int, help="training steps")
    p.add_argument("--eval-interval", type=int, help="steps between loss reports")
    p.add_argument("--eval-iters", type=int, help="batches averaged per loss report")
    p.add_argument("--lr", type=float, help="learning rate")
    p.add_argument("--dropout", type=float, help="dropout rate")
    p.add_argument("--seed", type=int, default=1337, help="random seed")
    p.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="cpu")
    p.add_argument("--prompt", default="def ", help="text to continue")
    p.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    p.add_argument("--max-new-tokens", type=int, default=300, help="characters to generate")
    p.add_argument("--save", help="save a checkpoint (weights, vocabulary, settings) here")
    p.add_argument("--load", help="load a checkpoint from here")
    p.add_argument("--generate-only", action="store_true", help="skip training (needs --load)")
    p.add_argument("--log", help="write a CSV of step, train loss, val loss here")
    args = p.parse_args(argv)
    if args.generate_only and not args.load:
        p.error("--generate-only needs --load")
    if not args.generate_only and not args.data_dir:
        p.error("--data-dir is required for training")
    if args.temperature <= 0:  # checked here too, so the error comes before any training
        p.error(f"--temperature must be > 0, got {args.temperature}")
    if not args.prompt:
        p.error("--prompt must not be empty")
    for key, value in PRESETS[args.preset].items():  # fill in what was not given
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main(argv=None):
    """Slides 22 and 25-26: read the text, split 90/10, build the model, train it while
    printing the losses, and show a sample before and after training."""
    args = parse_args(argv)
    start = time.perf_counter()
    random.seed(args.seed)        # Python's random module (unused here, seeded for safety)
    torch.manual_seed(args.seed)  # weights, batches, dropout, sampling: same seed, same run
    if args.device == "auto":     # best available: NVIDIA GPU, then Apple GPU, then CPU
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    device = args.device

    if args.load:  # vocabulary, model shape and weights from an earlier run
        checkpoint = torch.load(args.load, map_location=device, weights_only=True)
        tokenizer = CharTokenizer("".join(checkpoint["chars"]))
        for key in ("n_layer", "n_head", "n_embd", "block_size", "dropout"):
            setattr(args, key, checkpoint["settings"][key])  # the shape must match the weights

    if not args.generate_only:
        exts = [e if e.startswith(".") else "." + e for e in args.ext.split(",")]
        text, files = load_text(args.data_dir, exts, args.max_chars)
        if not args.load:
            tokenizer = CharTokenizer(text)
        data = torch.tensor(tokenizer.encode(text), dtype=torch.long)  # (N,) the text as ids
        # Slide 22: the first 90 % trains, the last 10 % validates. Contiguous on purpose:
        # with randomly picked characters, nearly every validation character would sit
        # between training characters, so the model would be tested on text it has
        # practically seen, and the validation loss would look better than it is.
        n = int(0.9 * len(data))
        splits = {"train": data[:n], "val": data[n:]}

    model = TinyGPT(tokenizer.vocab_size, args.n_layer, args.n_head, args.n_embd,
                    args.block_size, args.dropout).to(device)
    if args.load:
        model.load_state_dict(checkpoint["model"])

    print(f"model: n_layer {args.n_layer} | n_head {args.n_head} | n_embd {args.n_embd} | "
          f"block_size {args.block_size} | dropout {args.dropout}")
    if not args.generate_only:
        print(f"training: preset {args.preset} | batch_size {args.batch_size} | "
              f"max_iters {args.max_iters} | eval_interval {args.eval_interval} | "
              f"eval_iters {args.eval_iters} | lr {args.lr} | seed {args.seed}")
    print(f"device: {device} | torch {torch.__version__} | CPU threads {torch.get_num_threads()}")
    if not args.generate_only:
        print(f"data: {len(files)} files, {len(text):,} characters (max_chars {args.max_chars:,})"
              f" from {', '.join(args.data_dir)}")
    print(f"vocabulary: {tokenizer.vocab_size} characters {''.join(tokenizer.chars)!r}")
    if not args.generate_only:
        print(f"train: {len(splits['train']):,} characters | val: {len(splits['val']):,} characters")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    try:
        prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    except ValueError as err:  # e.g. "ä": a character the model has never seen
        raise SystemExit(f"error: --prompt: {err}")

    def show_sample(title):  # generate from the prompt and print the text
        out = generate(model, prompt, args.max_new_tokens, args.temperature)  # (1, P + new)
        print(f"--- {title} (prompt {args.prompt!r}, temperature {args.temperature}, "
              f"seed {args.seed}) ---")
        print(tokenizer.decode(out[0].tolist()))
        print("--- end of sample ---")

    if args.generate_only:
        show_sample("sample")
        return

    show_sample("sample before training, step 0")
    # AdamW: gradient descent that adapts the step size per parameter, plus a little
    # weight decay (PyTorch's default 0.01) that pulls weights towards zero.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ln_vocab = math.log(tokenizer.vocab_size)  # slide 21: the loss of blind guessing
    history = []                               # (step, train loss, val loss) for --log
    train_start = time.perf_counter()
    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss(model, splits, args.block_size, args.batch_size,
                                   args.eval_iters, device)
            line = (f"step {step} | train loss {losses['train']:.4f} | "
                    f"val loss {losses['val']:.4f} | {time.perf_counter() - train_start:.1f} s")
            if step == 0:
                line += f" | blind guessing: ln({tokenizer.vocab_size}) = {ln_vocab:.4f}"
            print(line)
            history.append((step, losses["train"], losses["val"]))
        if step == args.max_iters:
            break
        x, y = get_batch(splits["train"], args.block_size, args.batch_size, device)  # (B, T)
        _, loss = model(x, y)      # forward pass: how surprised is the model?
        optimizer.zero_grad()      # clear the gradients of the previous step
        loss.backward()            # backpropagation: d(loss)/d(parameter) for every parameter
        optimizer.step()           # move every parameter a little against its gradient
    train_time = time.perf_counter() - train_start

    show_sample(f"sample after training, step {args.max_iters}")
    print(f"training time {train_time:.1f} s | total time {time.perf_counter() - start:.1f} s")

    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        with open(args.log, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "train_loss", "val_loss"])
            writer.writerows([s, f"{tr:.4f}", f"{va:.4f}"] for s, tr, va in history)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "chars": tokenizer.chars,
                    "settings": vars(args)}, args.save)
        print(f"saved checkpoint to {args.save}")


if __name__ == "__main__":
    main()
