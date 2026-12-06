# EXPLAINED: `tiny_gpt.py`, part by part

This walks through `tiny_gpt.py` from top to bottom. For each class and function it gives what it does, the tensor shapes in and out, the lecture slide it matches (printed slide numbers of the Session 9 deck), and one likely question from Prof. Jehle with a short answer.

**Shape letters:**
- B = batch size (32 in the CPU preset)
- T = context length (at most block_size = 64)
- C = n_embd (128)
- hs = head size = C / n_head (32)
- V = vocabulary size (103 on our training text)

**Where the numbers come from.** Every number here comes from a real run or from a small computation with the real code. The training numbers are from `runs/cpu_first_run/stdout.txt`. The other computations are shown where they're used.

## The big picture (slide 17)

```
text "def total("
  → CharTokenizer            ids               (B, T)
  → token + position emb.    vectors           (B, T, C)
  → 4 × Block                vectors           (B, T, C)
  → norm_f → lm_head         one score/char    (B, T, V)
  → softmax, ÷ temperature, sample one character → append → repeat
```

Training uses the same pass. The scores are compared with the true next character, giving the loss (slide 21). The loss drives `backward()` and `optimizer.step()`.

---

## 0. Imports and `PRESETS`

**What it does.** The script imports only PyTorch and the standard library. `PRESETS` holds two named sets of settings, `cpu` and `gpu`. Any command-line option such as `--n-layer 6` replaces one value of the chosen preset.

**Prof. Jehle might ask:** *"Your brief said block_size 128. Why is the CPU preset 64?"*
**Answer:** With this architecture, the parameter count at block_size 64 is 257·V + 800,000. The lecture's 825,443 comes out exactly for V = 99, the lecture's vocabulary (slide 21). At block_size 128 no vocabulary size gives that number. So 64 reproduces the lecture's model. It also halves the work per step compared with 128, which matters for the 5-minute target on an ordinary laptop. With our 103 characters we get 826,471 parameters.

## 1. `CharTokenizer` (slides 4–5)

**What it does.** `chars = sorted(set(text))` is the vocabulary. `stoi` maps each character to its position in that list (its id).
- `encode` turns a string into a list of ids. A character that isn't in the vocabulary raises a `ValueError`, which `main` turns into a one-line error.
- `decode` turns ids back into text.

**Shapes.** `str` of length n → `list[int]` of length n, and back.

**Real example.** `"def total("` → `69 70 71 1 85 80 85 66 77 9`. These are exactly slide 5's numbers. Our vocabulary also starts with `\n` (id 0) followed by all 95 printable ASCII characters, so every ASCII character gets id = its ASCII code − 31. The 7 extra characters of our text (`ß … → ─ │ └ ├`) sort after `~`.

**Prof. Jehle might ask:** *"Why do you sort the characters?"*
**Answer:** A Python `set` has no fixed order. Sorting makes the ids depend only on *which* characters occur, so the same text always gives the same ids, and a saved model's vocabulary can be rebuilt from its character list. On slide 4's trade-off: characters make the tokenizer three lines of code, but the sequences get longer and the model has to learn spelling itself. With BPE, GPT-2 used 50,257 tokens.

## 2. `load_text` (slide 5, "the training text")

**What it does.** It collects every file ending in `--ext` below the given folders (recursively) and sorts them by path. It reads each one as UTF-8; a file that isn't UTF-8 is skipped with a printed warning. It joins the files with a newline and cuts the result at `max_chars`. It returns the text and the list of files.

**Our default text.** `asyncio`, `email` and `json` from the Python 3.14 standard library: 70 files and 970,463 characters. That is below the 1,000,000 cap, so nothing is cut.

**Prof. Jehle might ask:** *"Why sort the files?"*
**Answer:** `rglob` returns files in directory order, which depends on the file system. Sorting fixes the training text, so the vocabulary, the split and the whole run are the same every time. It also fixes *which* text ends up in validation, the last 10 %.

## 3. `get_batch` (slide 24: "random windows; the target is shifted by one character")

**What it does.** It picks B random start positions. `x` is the 64 ids starting at each position. `y` is the same window moved one character to the right.

**Shapes.** `data (N,)` → `x (B, T)`, `y (B, T)`, moved to the device.

**Prof. Jehle might ask:** *"How many training examples are in one window?"*
**Answer:** 64. At position t the model sees `x[0..t]` and must predict `y[t] = x[t+1]`. Thanks to the causal mask, all 64 predictions (contexts of length 1 to 64) are trained in one pass. One batch holds 32 × 64 = 2,048 predictions.

## 4. `Head` (slides 13–15)

**What it does.** Three learned linear maps turn every token vector into a **query**, a **key** and a **value**, with hs = 32 numbers each:
1. Every query is multiplied with every key, giving one score per pair (slide 14).
2. The scores are scaled by 1/√hs.
3. The **causal mask** sets every pair "token looks at a later token" to −∞ (slide 15).
4. Softmax turns each row into weights that sum to 1.
5. Dropout (training only).
6. Each token's output is the weighted sum of the values.

`tril` is a lower-triangular matrix of ones, registered as a *buffer*. That means it moves to the GPU with `.to(device)` and is saved with the model, but it is not trained.

**Shapes.** `x (B, T, C)` → `q, k, v (B, T, hs)` → `wei = q @ kᵀ (B, T, T)` → `out = wei @ v (B, T, hs)`.

**Prof. Jehle might ask:** *"Why divide by √head_size?"*
**Answer:** If the entries of q and k have variance about 1, their dot product over hs entries has variance about hs (32 here). Large scores make softmax nearly one-hot: one token takes all the weight, and the gradients for the others vanish. Dividing by √hs brings the variance back to about 1. In the worked example below, scaling changes the weight "it" puts on "invoice" from 0.632 to 0.517. A follow-up might be *"why −∞ and not 0?"*: e⁰ = 1 would still give a masked token weight, while e^(−∞) = 0 removes it, and the row still sums to 1.

### Worked example: one head on four tokens

This uses the real `Head` class, `Head(n_embd=2, head_size=2, block_size=4, dropout=0.0)`, with hand-set weights. The tokens are slide 14's words: *invoice, order, sent, it*. Two numbers per vector stand in for the 32 a real head has.
- **Keys:** the key map is the identity, so the keys are slide 14's keys.
- **Queries:** the query map is chosen so that "it" gets slide 14's query (1, 0.5).
- **Values:** the value map swaps the two numbers.

The full matrices printed by the code:

| step | invoice | order | sent | it |
|---|---|---|---|---|
| input x | (2, 1) | (1.5, −1) | (0.5, 1) | (0, 1) |
| query q | (2, −0.5) | (−0.25, −1.25) | (1.25, 0.25) | **(1, 0.5)** |
| key k | (2, 1) | (1.5, −1) | (0.5, 1) | (0, 1) |
| value v | (1, 2) | (−1, 1.5) | (1, 0.5) | (1, 0) |

**The row for "it", step by step**, each computed by the code:

| | invoice | order | sent | it (itself) |
|---|---|---|---|---|
| score q·k | 1·2 + 0.5·1 = **2.5** | 1·1.5 + 0.5·(−1) = **1.0** | 1·0.5 + 0.5·1 = **1.0** | 1·0 + 0.5·1 = 0.5 |
| scaled ÷ √2 | 1.768 | 0.707 | 0.707 | 0.354 |
| softmax weight | **0.517** | 0.179 | 0.179 | 0.126 |
| without the ÷ √2 | 0.632 | 0.141 | 0.141 | 0.086 |

The scores 2.5, 1.0 and 1.0 are slide 14's. Slide 14 had no "it looking at itself". In the code a token always sees itself, so that pair is the extra column.

Output for "it" = 0.517·(1, 2) + 0.179·(−1, 1.5) + 0.179·(1, 0.5) + 0.126·(1, 0) = **(0.642, 1.391)**. The last digit is affected by rounding the weights. So "it" now carries mostly the information of "invoice".

The whole 4 × 4 weight matrix after the mask and softmax:

```
             invoice  order   sent    it
invoice  [   1.000    0.000   0.000   0.000 ]   ← sees only itself
order    [   0.135    0.865   0.000   0.000 ]
sent     [   0.582    0.263   0.155   0.000 ]
it       [   0.517    0.179   0.179   0.126 ]   ← every row sums to 1
```

Everything above the diagonal is 0: that's the causal mask. The step-by-step result equals `Head.forward(x)`, which `torch.allclose` confirmed (it returned `True`). To rerun the example from this folder:

```python
import torch
from tiny_gpt import Head
x = torch.tensor([[[2.0, 1.0], [1.5, -1.0], [0.5, 1.0], [0.0, 1.0]]])   # (1, 4, 2)
head = Head(n_embd=2, head_size=2, block_size=4, dropout=0.0)
with torch.no_grad():
    head.key.weight.copy_(torch.eye(2))
    head.query.weight.copy_(torch.tensor([[0.5, 1.0], [-0.5, 0.5]]))
    head.value.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    print(head(x))   # last row: tensor([0.642, 1.391])
```

## 5. `MultiHeadAttention` (slide 15)

**What it does.** It runs n_head = 4 heads of 32 numbers side by side and joins their outputs back to 128 numbers (`torch.cat`). `proj` is a Linear(128 → 128) that combines what the heads found, followed by dropout.

**Shapes.** `(B, T, C)` → 4 × `(B, T, 32)` → cat `(B, T, C)` → proj `(B, T, C)`.
**Parameters per block (computed).** 4 × 3 × 128 × 32 = 49,152 for q/k/v, plus 16,512 for proj, gives 65,664.

**Prof. Jehle might ask:** *"Is it more expensive to have 4 heads of 32 than 1 head of 128?"*
**Answer:** No. The q/k/v parameters are 3 × 128 × 128 either way. The difference is that every head has its own softmax, so 4 heads can attend to 4 different things at once (slide 15: what "it" refers to, the matching bracket, the indentation above). One wide head produces only one weighting per token.

## 6. `FeedForward` (slide 18, "thinking alone")

**What it does.** For every token separately: Linear 128 → 512, then ReLU, then Linear 512 → 128, then dropout. Tokens don't exchange anything here; that already happened in attention.

**Shapes.** `(B, T, C)` → `(B, T, 4C)` → `(B, T, C)`.
**Parameters per block (computed).** 131,712, two thirds of the block's 197,888.

**Prof. Jehle might ask:** *"What is the ReLU for?"*
**Answer:** Without a non-linearity, two linear layers collapse into one: W₂(W₁x) = (W₂W₁)x. ReLU (max(0, x)) lets the block compute non-linear features. GPT-2 uses GELU, a smooth version of ReLU; at this size either works.

## 7. `Block` (slide 18)

**What it does.** Pre-norm, exactly as on the slide:
1. `x = x + attn(norm1(x))`: tokens exchange information (the meeting).
2. `x = x + ffwd(norm2(x))`: each token works on its own (thinking alone).

`LayerNorm` rescales each token vector to mean 0 and variance 1, then applies a learned scale and shift.

**Shapes.** `(B, T, C)` → `(B, T, C)`. The shape is unchanged, which is why blocks can be stacked.

**Prof. Jehle might ask:** *"What do the residual connections buy you?"*
**Answer:** Each sub-layer *adds* a correction instead of replacing x ("add, don't replace"). In backpropagation the gradient passes through the `+` unchanged, straight down to the lower blocks, so a deep stack still trains. Normalising *before* each sub-layer (pre-norm, as in GPT-2) keeps the scale of the input steady.

## 8. `TinyGPT` (slides 7–8, 17, 21)

**What it does.**
- `token_embedding` is a V × C table: the id picks a row (slide 7).
- `position_embedding` is a block_size × C table: one learned vector per position, added to the token vector (slide 8).
- Then come the 4 blocks, a final `norm_f`, and `lm_head`, a Linear(C → V) with one score per character.
- Given targets, `forward` also returns the cross-entropy loss, the mean of −ln p(true next character).

**Shapes.** `idx (B, T)` → tok `(B, T, C)` + pos `(T, C)` (added to every row of the batch) → blocks `(B, T, C)` → logits `(B, T, V)`. The loss is a scalar. For `cross_entropy` the logits are viewed as `(B·T, V)` and the targets as `(B·T,)`, but the logits are *returned* as `(B, T, V)`.

**Parameters, CPU preset (computed):**

| part | parameters |
|---|---|
| token_embedding 103 × 128 | 13,184 |
| position_embedding 64 × 128 | 8,192 |
| 4 blocks × 197,888 | 791,552 |
| norm_f | 256 |
| lm_head 128 × 103 + 103 | 13,287 |
| **total** | **826,471** |

**Prof. Jehle might ask:** *"What should the loss be before training, and what did you get?"*
**Answer:** Blind guessing among 103 characters gives ln 103 = 4.635 (slide 21). Our step 0 was train 4.540 and val 4.574, a bit *below* that.

I checked why with the real step-0 model. By chance, the random weights give the space character an average probability of 0.0157 instead of 1/103 = 0.0097, and space makes up 28.9 % of the training text. So the untrained model guesses slightly better than uniform. Without a custom weight init (none is used; see "Left out" below), the start is "close to ln V", not exactly ln V.

## 9. `generate` (slides 17, 25)

**What it does.** It first rejects temperature ≤ 0 with a `ValueError`, then switches the model to eval mode (no dropout). Then it repeats `max_new_tokens` times:
1. Crop the ids to the last `block_size`.
2. Run the model.
3. Take the scores of the *last* position and divide them by the temperature.
4. Softmax, then draw one character with `torch.multinomial`.
5. Append it.

At the end it restores the mode it found. `@torch.no_grad()` skips the bookkeeping for gradients.

**Shapes.** Prompt `(B, T₀)` → output `(B, T₀ + max_new_tokens)`. Inside each step: logits `(B, T, V)` → last position `(B, V)` → probabilities `(B, V)` → next id `(B, 1)`.

**Prof. Jehle might ask:** *"What exactly does temperature do, and why not allow 0?"*
**Answer:** The scores are divided by T before softmax. T < 1 widens the gaps, so the favourite character gets even more probability: safe but repetitive text. T > 1 shrinks the gaps: flatter, more random text. As T approaches 0, sampling approaches always taking the top character. T = 0 itself would divide by zero, and a negative T would turn the ranking upside down, so both are rejected. The crop is needed because the model has position vectors for only 64 positions.

## 10. `estimate_loss` (slides 21–22)

**What it does.** In eval mode and without gradients, it averages the loss over `eval_iters` = 50 random batches, for the train part and for the val part separately.

**Shapes.** Each batch is `x, y (B, T)` → a scalar loss. It returns `{"train": float, "val": float}`.

**Prof. Jehle might ask:** *"Why switch to `model.eval()` for this?"*
**Answer:** Dropout is random noise meant for training. It would make the measured loss noisier and a bit too high. `no_grad` skips storing what backprop would need, so it's faster and uses less memory. Averaging 50 batches means each printed number rests on 50 × 2,048 = 102,400 predictions instead of 2,048.

## 11. `parse_args` (no slide: the command line)

**What it does.** It defines the options of the brief. Model and training options default to `None`, and after parsing, every `None` is filled from the chosen preset. It catches mistakes before any training starts:
- `--generate-only` without `--load`
- no `--data-dir`
- temperature ≤ 0
- an empty prompt

**Prof. Jehle might ask:** *"What does `--preset cpu --n-layer 6` give you?"*
**Answer:** Everything from the cpu preset, except 6 blocks instead of 4. The preset fills in only what wasn't given on the command line.

## 12. `main` (slides 22, 25–26)

**What it does, in order:**
1. Seeds Python's `random` and `torch`. The same seed gives the same weights, batches, dropout and samples.
2. Picks the device; `auto` means CUDA, then Apple MPS, then CPU.
3. Loads a checkpoint if `--load` was given: vocabulary, model shape and weights.
4. Reads the text, builds the tokenizer and encodes the whole text into one tensor of ids.
5. **Splits it 90 / 10 in one cut**: train is `data[:n]`, val is `data[n:]`.
6. Builds the model and prints the settings, device, data, vocabulary, split sizes and parameter count.
7. Prints a sample from the untrained model (step 0).
8. **The training loop.** Every `eval_interval` steps, and after the last step, it prints `step N | train loss | val loss | seconds` (step 0 also shows ln V). Each step itself is:
   - `get_batch`, then forward (the loss)
   - `zero_grad` clears the old gradients
   - `backward` computes d(loss)/d(parameter) for all 826,471 parameters
   - `optimizer.step` moves each parameter a little downhill
9. Prints a sample after training and the times, then writes the CSV (`--log`) and the checkpoint (`--save`).

The optimizer is **AdamW**: gradient descent that adapts the step size per parameter, plus PyTorch's default weight decay of 0.01, which pulls weights slightly towards zero.

**Prof. Jehle might ask:** *"Why split the text in one cut instead of picking random characters for validation?"*
**Answer:** With a random choice, nearly every validation character would sit between training characters. The model would be tested on text it has practically seen, and the validation loss would look better than it really is (slide 22). With one cut, the last 97,047 characters are text the model never trains on: the end of `email` (`mime/*`, `parser.py`, `policy.py`, `quoprimime.py`, `utils.py`) and all of `json`.

---

## Left out on purpose (the brief's "no silent magic")

- **Custom weight initialisation.** PyTorch's defaults are used: Linear weights uniform in ±1/√fan_in, Embedding N(0, 1), LayerNorm scale 1 and shift 0. That is why the step-0 loss is near ln V but not on it.
- **Gradient clipping, learning-rate schedule, weight tying.** None is needed for a model this small.

## More questions you may get

- **"If I run it again, do I get the same result?"** Yes, on the same machine and device with the same number of CPU threads. `runs/cpu_first_run` and `runs/baseline` are two separate runs with seed 1337. Their loss CSVs are identical, and so are the samples, character for character; only the times differ (106.2 s vs 106.1 s). With a different thread count, the numbers change in the 4th decimal: at step 200 we saw val loss 2.4174 with 1 thread and 2.4169 with 2 threads. Floating-point sums come out slightly different when they are added up in a different order.
- **"Does `--max-chars` make training faster?"** Hardly. A step costs the same however long the text is: batch_size × block_size characters per step. The cap only limits how much *different* text the model sees, and the overfitting experiment uses exactly that.
- **"Where is the knowledge?"** In the 826,471 learned numbers. The code is about 380 lines with comments (slide 24: "the knowledge is not in the code").
- **"Why is your val loss well above the train loss at the end?"** There are two reasons. The val part is mostly a package the model never trained on (`json`, plus the end of `email`). And a model this size partly memorises its training text. The overfitting experiment isolates the second reason.
