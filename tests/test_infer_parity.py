"""Parity of the numpy inference path against the torch reference model."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from config import Config  # noqa: E402
from infer_np import NumpyMiniGPT  # noqa: E402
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
