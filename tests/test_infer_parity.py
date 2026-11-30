"""Parity of the numpy inference path against the torch reference model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from config import Config  # noqa: E402
from checkpoint import load_checkpoint  # noqa: E402
from infer_np import NumpyMiniGPT, load_weights  # noqa: E402
from model import MiniGPT  # noqa: E402


VOCAB = 30
PROMPTS = [[1, 2, 3], [5], [7, 3, 9, 11, 2, 28, 0, 14, 6, 6, 21, 13]]


def _build() -> tuple[MiniGPT, NumpyMiniGPT]:
    config = Config(block_size=128, n_layer=2, n_head=2, n_embd=32)
    torch.manual_seed(0)
    reference = MiniGPT(VOCAB, config).eval()
    params = {k: v.detach().numpy().copy() for k, v in reference.state_dict().items()}
    return reference, NumpyMiniGPT(params, config, VOCAB)


@pytest.fixture(scope="module")
def models() -> tuple[MiniGPT, NumpyMiniGPT]:
    return _build()


def test_random_weights_logits_match(models: tuple[MiniGPT, NumpyMiniGPT]) -> None:
    reference, ported = models
    for prompt in PROMPTS:
        with torch.no_grad():
            expected, _, _ = reference(torch.tensor([prompt]))
        got, _ = ported.forward(prompt)
        delta = np.max(np.abs(got - expected[0].numpy()))
        assert delta <= 1e-4, f"max |delta| = {delta}"


def test_random_weights_greedy_match(models: tuple[MiniGPT, NumpyMiniGPT]) -> None:
    reference, ported = models
    for prompt in PROMPTS:
        expected = reference.generate(
            torch.tensor([prompt]), 40, temperature=0.0, use_kv_cache=True
        )[0].tolist()
        for use_cache in (True, False):
            got = ported.generate(
                prompt, 40, 0.0, None, use_cache, np.random.default_rng(0)
            )
            assert got == expected, f"use_kv_cache={use_cache}"


REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = REPO_ROOT / "checkpoints" / "shakespeare.pt"
WEIGHTS = REPO_ROOT / "weights" / "shakespeare-step5000.npz"
DEPLOY_MEASUREMENT = REPO_ROOT / "measurements" / "deploy-torch.json"
REAL_PROMPTS = ["ROMEO:", "JULIET:\n", "First Citizen:\n"]
NEW_TOKENS = 96


@pytest.fixture(scope="module")
def real_models():
    if not CHECKPOINT.exists():
        pytest.skip(f"{CHECKPOINT} not present")
    reference, tokenizer, _ = load_checkpoint(CHECKPOINT, torch.device("cpu"))
    ported, vocab, _ = load_weights(WEIGHTS)
    assert vocab.stoi == tokenizer.stoi
    return reference, ported, tokenizer


def test_real_checkpoint_logits_greedy_and_margin(real_models) -> None:
    reference, ported, tokenizer = real_models
    worst_delta = 0.0
    min_margin = float("inf")
    for text in REAL_PROMPTS:
        prompt = tokenizer.encode_ids(text)
        expected = reference.generate(
            torch.tensor([prompt]), NEW_TOKENS, temperature=0.0, use_kv_cache=True
        )[0].tolist()
        assert (
            reference.generate(
                torch.tensor([prompt]), NEW_TOKENS, temperature=0.0, use_kv_cache=False
            )[0].tolist()
            == expected
        )
        for use_cache in (True, False):
            got = ported.generate(
                prompt, NEW_TOKENS, 0.0, None, use_cache, np.random.default_rng(0)
            )
            assert got == expected, f"{text!r} use_kv_cache={use_cache}"

        # Logits of every decoding step: row t of a causal forward over the
        # final sequence is the distribution used to pick token t + 1.
        full = torch.tensor([expected[:-1]])
        with torch.no_grad():
            torch_logits = reference(full)[0][0]
        np_logits, _ = ported.forward(expected[:-1])
        steps = slice(len(prompt) - 1, None)
        delta = float(np.max(np.abs(np_logits[steps] - torch_logits[steps].numpy())))
        worst_delta = max(worst_delta, delta)
        assert delta <= 1e-4, f"{text!r}: max |delta logits| = {delta}"

        # Same check through the incremental KV-cache path.
        logits, cache = ported.forward(expected[: len(prompt)])
        rows = [logits[-1]]
        for token in expected[len(prompt) : -1]:
            logits, cache = ported.forward([token], cache)
            rows.append(logits[-1])
        cached_delta = float(
            np.max(np.abs(np.stack(rows) - torch_logits[steps].numpy()))
        )
        assert cached_delta <= 1e-4, f"{text!r}: cached max |delta| = {cached_delta}"

        top2 = torch.topk(torch_logits[steps], 2, dim=-1).values
        margin = float((top2[:, 0] - top2[:, 1]).min())
        min_margin = min(min_margin, margin)
    print(f"max |delta logits| = {worst_delta:.3e}, min top1-top2 margin = {min_margin:.3e}")
    assert min_margin >= 1e-3, f"min top-1/top-2 margin {min_margin} < 1e-3"


def test_real_checkpoint_matches_recorded_greedy_output(real_models) -> None:
    _, ported, tokenizer = real_models
    if not DEPLOY_MEASUREMENT.exists():
        pytest.skip(f"{DEPLOY_MEASUREMENT} not present")
    recorded = json.loads(DEPLOY_MEASUREMENT.read_text())["greedy_output"]
    ids = ported.generate(
        tokenizer.encode_ids("ROMEO:"), NEW_TOKENS, 0.0, None, True, np.random.default_rng(0)
    )
    assert tokenizer.decode(ids) == recorded
