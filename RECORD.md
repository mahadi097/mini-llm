# Record: Exercise 8, Part 3: training a mini LLM (`tiny_gpt.py`)

All runs were made on 5 Dec 2026 on an Apple M3 Max: macOS, on the CPU with 12 threads, Python 3.14.6, PyTorch 2.15.0. Every number below is copied from the run files named in brackets.

## Settings and parameters (`runs/baseline/stdout.txt`)

- **Model (CPU preset):** 4 blocks, 4 heads, n_embd 128, block_size 64, dropout 0.1, giving **826,471 parameters**.
- **Training:** batch_size 32, 2,000 steps, AdamW with lr 0.001, seed 1337. The loss is reported every 250 steps, averaged over 50 batches.
- **Text:** `asyncio`, `email` and `json` from the Python 3.14.6 standard library. That is 70 files and 970,463 characters, with a vocabulary of 103 characters. Train is 873,416 characters; val is 97,047, the last 10 %.

## Loss at start, middle and end (`runs/baseline/loss.csv`)

| | start (step 0) | middle (step 1,000) | end (step 2,000) |
|---|---|---|---|
| train loss | 4.5400 | 1.2784 | 1.0886 |
| val loss | 4.5744 | 1.7994 | 1.6276 |

Blind guessing would score ln 103 = 4.6347. Training took 104.4 s, the whole run 106.1 s. In a Linux container limited to 4 cores, as a stand-in for an ordinary laptop, the same run took 141.9 s (`runs/timing_docker_4cores/`).

## Samples (prompt `def `, temperature 0.8)

Start (step 0, untrained), first line:
```
def \=sc<;O6Ai*Y→q→dTz Hi─ea``-FR│T@K@)(nQ*:p├"q@]4=8"Arv?├Q<U=*~}WmV))&T87_kw_qß<9"K[pb\xfmPEZ OXQv8;M
```
End (step 2,000), first lines:
```
def get(self):
        self._waite_future()
        self._timeout_headers.append(file)
            if header is not None:
                self._mimk.set_pipe()
```

## Experiment 1: temperature (`runs/temperature/`, same checkpoint, seed 1337)

- **0.3:** `def _self_cancel_size(self, sock, sock, self._close_transport, **kw)`. Plausible but repetitive. After three lines the sample turns into one long run of spaces.
- **0.8:** varied, Python-shaped code with invented names (`self._make_sage_resume_signal = fut`), and mostly plausible indentation.
- **1.5:** rare characters and broken words (`reven Unc532`, `@))`); the structure falls apart.

Observation: low temperature plays safe until it gets stuck, high temperature invents freely until nothing is valid, and 0.8 sits in between.

## Experiment 2: model size (same text, 2,000 steps each)

| | blocks × n_embd (heads) | parameters | training time | train loss | val loss |
|---|---|---|---|---|---|
| small (`size_small`) | 2 × 64 (2) | 117,095 | 29.3 s | 1.4945 | 1.9609 |
| CPU preset (`baseline`) | 4 × 128 (4) | 826,471 | 104.4 s | 1.0886 | 1.6276 |
| large (`size_large`) | 6 × 192 (6) | 2,718,055 | 236.7 s | 0.9114 | 1.5583 |

Observation: compared with the small model, the large one has 23 times the parameters, takes 8 times as long, and its val loss is 0.40 lower. The gap between train and val loss grows with size: 0.47, 0.54, 0.65. The large model's best val loss was 1.5064 at step 1,750, and it was higher again at step 2,000.

## Experiment 3: overfitting (`runs/overfit/`: `--max-chars 100000 --max-iters 5000`)

The text is only the first 100,000 characters: the first 5 files of `asyncio`, cut inside `base_subprocess.py`. That gives a vocabulary of 93 characters and 823,901 parameters. Train is 90,000 characters, val 10,000.

| step | 0 | 1,250 | 2,500 | 3,750 | 5,000 |
|---|---|---|---|---|---|
| train loss | 4.5984 | 0.7873 | 0.5408 | 0.4217 | 0.3548 |
| val loss | 4.6195 | **1.1920** | 1.2669 | 1.3409 | 1.3846 |

Observation: the val loss was lowest at step 1,250 and then rose, while the train loss kept falling to 0.3548. From that point the model memorises its 90,000 training characters instead of learning patterns that carry over to new text (slide 22). Its val text is the end of the same `asyncio` files, which is closer to its training text than the baseline's val text (`json` and the end of `email`). That is why its val losses are lower than the baseline's.

## A surprise

> ✍️ **TODO (you): write the surprise here, in your own words.**
