"""Tests for tiny_gpt.py, written before the model (as the brief asks).

Every test uses a tiny model (2 blocks, 16 numbers per token, context of 8),
so the whole file runs in a few seconds on a CPU.  Run it with:  pytest -q
"""
import math

import pytest
import torch

from tiny_gpt import CharTokenizer, TinyGPT, generate, get_batch, load_text, main

# A little Python text; its distinct characters form the test vocabulary.
TEXT = "def add(a, b):\n    return a + b\n\nx = add(1, 2)\nprint(x)\n"
# Tiny model settings, so each test takes milliseconds.
TINY = dict(n_layer=2, n_head=2, n_embd=16, block_size=8, dropout=0.0)


@pytest.fixture
def tokenizer():
    return CharTokenizer(TEXT)


@pytest.fixture
def model(tokenizer):
    torch.manual_seed(0)  # the same random weights in every test run
    m = TinyGPT(vocab_size=tokenizer.vocab_size, **TINY)
    m.eval()  # evaluation mode: no dropout, so outputs are deterministic
    return m


# --- tokenizer (slides 4-5) ---------------------------------------------------

def test_tokenizer_round_trip(tokenizer):
    s = "print(add(a, b))\n"
    assert tokenizer.decode(tokenizer.encode(s)) == s


def test_return_x_is_eight_tokens(tokenizer):
    # one token per character: r e t u r n (space) x
    assert len(tokenizer.encode("return x")) == 8


def test_id_is_position_in_sorted_vocabulary(tokenizer):
    assert tokenizer.chars == sorted(set(TEXT))
    assert tokenizer.encode("a") == [tokenizer.chars.index("a")]


def test_unknown_character_gives_clear_error(tokenizer):
    with pytest.raises(ValueError, match="not in the vocabulary"):
        tokenizer.encode("€")


# --- data ------------------------------------------------------------------------

def test_load_text_sorts_filters_and_caps(tmp_path):
    (tmp_path / "b.py").write_text("B")
    (tmp_path / "a.py").write_text("A")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.py").write_text("C")
    (tmp_path / "notes.txt").write_text("not python")
    text, files = load_text([tmp_path], [".py"], max_chars=1000)
    assert [f.name for f in files] == ["a.py", "b.py", "c.py"]  # sorted by path, .txt skipped
    assert text == "A\nB\nC"                                    # files joined with a newline
    text, _ = load_text([tmp_path], [".py"], max_chars=3)
    assert text == "A\nB"                                       # capped at max_chars


def test_get_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)  # a "text" where token i is simply the number i
    x, y = get_batch(data, block_size=8, batch_size=4, device="cpu")
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)  # every target is the next token of the text


# --- model (slides 7-21) -------------------------------------------------------

def test_forward_shapes(model, tokenizer):
    B, T, V = 4, TINY["block_size"], tokenizer.vocab_size
    idx = torch.randint(V, (B, T))
    targets = torch.randint(V, (B, T))
    logits, loss = model(idx, targets)
    assert logits.shape == (B, T, V)  # one score per vocabulary character, at every position
    assert loss.dim() == 0            # the loss is a single number
    logits, loss = model(idx)         # without targets there is nothing to compare against
    assert logits.shape == (B, T, V) and loss is None


def test_untrained_loss_is_close_to_ln_vocab_size(model, tokenizer):
    # slide 21: a model that knows nothing is like blind guessing, loss = ln(vocab_size)
    torch.manual_seed(1)
    B, T, V = 32, TINY["block_size"], tokenizer.vocab_size  # 256 positions, a stable average
    idx = torch.randint(V, (B, T))
    targets = torch.randint(V, (B, T))
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(V)) < 0.3


def test_causal_mask_hides_the_future(model, tokenizer):
    torch.manual_seed(2)
    T, V = TINY["block_size"], tokenizer.vocab_size
    idx = torch.randint(V, (1, T))
    t = 5
    changed = idx.clone()
    changed[0, t] = (idx[0, t] + 1) % V  # a different token at position t only
    logits_before, _ = model(idx)
    logits_after, _ = model(changed)
    # positions before t cannot see position t, so their logits must not change
    assert torch.allclose(logits_before[:, :t], logits_after[:, :t])
    # sanity check that the test can fail: from position t on, the change is visible
    assert not torch.allclose(logits_before[:, t:], logits_after[:, t:])


# --- generation (slide 17) -------------------------------------------------------

def test_generate_length_and_same_seed_same_output(model, tokenizer):
    prompt = torch.tensor([tokenizer.encode("def ")])  # (1, 4)
    new = 20  # more than block_size (8), so the context has to be cropped
    torch.manual_seed(3)
    out1 = generate(model, prompt, max_new_tokens=new, temperature=1.0)
    torch.manual_seed(3)
    out2 = generate(model, prompt, max_new_tokens=new, temperature=1.0)
    assert out1.shape == (1, prompt.shape[1] + new)
    assert torch.equal(out1[:, :prompt.shape[1]], prompt)  # the prompt stays at the front
    assert torch.equal(out1, out2)                          # same seed, same text


@pytest.mark.parametrize("temperature", [0, -0.5])
def test_temperature_must_be_positive(model, tokenizer, temperature):
    prompt = torch.tensor([tokenizer.encode("def ")])
    with pytest.raises(ValueError):
        generate(model, prompt, max_new_tokens=5, temperature=temperature)


# --- the command line, end to end --------------------------------------------------

def test_main_trains_saves_loads_and_generates(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (data / "code.py").write_text(TEXT * 20)
    ckpt, log = tmp_path / "model.pt", tmp_path / "loss.csv"
    tiny = ["--n-layer", "1", "--n-head", "2", "--n-embd", "16", "--block-size", "8",
            "--batch-size", "4", "--max-iters", "4", "--eval-interval", "2", "--eval-iters", "2"]
    main(["--data-dir", str(data), *tiny, "--max-new-tokens", "10",
          "--save", str(ckpt), "--log", str(log)])
    assert ckpt.exists()
    rows = log.read_text().splitlines()
    assert rows[0] == "step,train_loss,val_loss"
    assert [row.split(",")[0] for row in rows[1:]] == ["0", "2", "4"]
    capsys.readouterr()  # forget the training output
    # generate-only needs no --data-dir: vocabulary and settings come from the checkpoint
    main(["--load", str(ckpt), "--generate-only", "--prompt", "def ", "--max-new-tokens", "10"])
    assert "def " in capsys.readouterr().out


def test_generate_only_needs_load():
    with pytest.raises(SystemExit):  # argparse reports the error and exits
        main(["--generate-only"])
