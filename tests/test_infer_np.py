"""Tests for the numpy-only Mini-GPT inference path (no torch required)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from config import Config
from infer_np import NumpyMiniGPT, gelu, sample_next


VOCAB = 30


def tiny_config() -> Config:
    return Config(block_size=128, n_layer=2, n_head=2, n_embd=32)


@pytest.fixture(scope="module")
def model() -> NumpyMiniGPT:
    return NumpyMiniGPT.random(VOCAB, tiny_config(), seed=0)


def test_forward_shape_and_dtype(model: NumpyMiniGPT) -> None:
    logits, cache = model.forward([1, 2, 3, 4, 5])
    assert logits.shape == (5, VOCAB)
    assert logits.dtype == np.float32
    assert len(cache) == 2
    for k, v in cache:
        assert k.shape == (2, 5, 16)
        assert v.shape == (2, 5, 16)


def test_causal(model: NumpyMiniGPT) -> None:
    a, _ = model.forward([1, 2, 3, 4, 5])
    b, _ = model.forward([1, 2, 3, 4, 9])
    assert np.array_equal(a[:4], b[:4])
    assert not np.allclose(a[4], b[4])


def test_kv_cache_matches_full_forward(model: NumpyMiniGPT) -> None:
    ids = [3, 1, 4, 1, 5, 9, 2, 6]
    full, _ = model.forward(ids)
    prefill, cache = model.forward(ids[:3])
    parts = [prefill]
    for token in ids[3:]:
        step, cache = model.forward([token], cache)
        parts.append(step)
    assert np.allclose(np.concatenate(parts), full, atol=1e-5)


def test_generate_cache_equals_no_cache_greedy(model: NumpyMiniGPT) -> None:
    prompt = [2, 7, 1, 8]
    rng = np.random.default_rng(0)
    with_cache = model.generate(prompt, 20, 0.0, None, True, rng)
    without_cache = model.generate(prompt, 20, 0.0, None, False, rng)
    assert with_cache == without_cache
    assert len(with_cache) == len(prompt) + 20
    assert with_cache[: len(prompt)] == prompt


def test_fill_context_exactly(model: NumpyMiniGPT) -> None:
    rng = np.random.default_rng(0)
    prompt = [i % VOCAB for i in range(96)]
    for use_cache in (True, False):
        out = model.generate(prompt, 32, 0.8, 5, use_cache, rng)
        assert len(out) == 128
    with pytest.raises(ValueError):
        model.generate([1] * 120, 9, 0.0, None, True, rng)
    with pytest.raises(ValueError):
        model.generate([1] * 120, 9, 0.0, None, False, rng)


def test_forward_rejects_bad_input(model: NumpyMiniGPT) -> None:
    with pytest.raises(ValueError):
        model.forward([])
    with pytest.raises(ValueError):
        model.forward([1] * 129)
    _, cache = model.forward([1] * 100)
    with pytest.raises(ValueError):
        model.forward([1] * 29, cache)
    with pytest.raises(ValueError):
        model.forward([VOCAB])
    with pytest.raises(ValueError):
        model.forward([-1])


def test_generate_rejects_negative_budget(model: NumpyMiniGPT) -> None:
    with pytest.raises(ValueError):
        model.generate([1], -1, 0.0, None, True, np.random.default_rng(0))


def test_zero_new_tokens_returns_prompt(model: NumpyMiniGPT) -> None:
    rng = np.random.default_rng(0)
    for use_cache in (True, False):
        assert model.generate([4, 5, 6], 0, 0.8, 5, use_cache, rng) == [4, 5, 6]
    assert model.generate([1] * 128, 0, 0.8, 5, True, rng) == [1] * 128


def test_top_k_bounds(model: NumpyMiniGPT) -> None:
    prompt = [1, 2, 3]
    greedy = model.generate(prompt, 12, 0.0, None, True, np.random.default_rng(0))
    for top_k in (1, 30, 65, 1000):
        out = model.generate(prompt, 12, 0.8, top_k, True, np.random.default_rng(0))
        assert len(out) == 15
    top1 = model.generate(prompt, 12, 0.8, 1, True, np.random.default_rng(0))
    assert top1 == greedy
    # temperature=0 ignores top_k entirely.
    assert model.generate(prompt, 12, 0.0, 5, True, np.random.default_rng(0)) == greedy


def test_top_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        sample_next(np.zeros(4, dtype=np.float32), 1.0, 0, np.random.default_rng(0))


def test_top_k_keeps_ties() -> None:
    rng = np.random.default_rng(0)
    logits = np.array([1, 3, 3, 0], dtype=np.float32)
    picks = {sample_next(logits, 1.0, 1, rng) for _ in range(200)}
    assert picks == {1, 2}


def test_sample_next_greedy_returns_int() -> None:
    token = sample_next(np.array([0.1, 2.0, 0.3], dtype=np.float32), 0.0, None, np.random.default_rng(0))
    assert token == 1
    assert type(token) is int


def test_same_seed_same_output(model: NumpyMiniGPT) -> None:
    a = model.generate([1, 2, 3], 20, 0.8, 5, True, np.random.default_rng(7))
    b = model.generate([1, 2, 3], 20, 0.8, 5, True, np.random.default_rng(7))
    assert a == b


def test_missing_param_rejected() -> None:
    config = tiny_config()
    params = NumpyMiniGPT.random(VOCAB, config).params
    key = "blocks.1.mlp.fc_out.bias"
    del params[key]
    with pytest.raises(ValueError, match="blocks.1.mlp.fc_out.bias"):
        NumpyMiniGPT(params, config, VOCAB)


def test_wrong_shape_rejected() -> None:
    config = tiny_config()
    params = NumpyMiniGPT.random(VOCAB, config).params
    params["lm_head.weight"] = np.zeros((VOCAB + 1, config.n_embd), dtype=np.float32)
    with pytest.raises(ValueError, match="lm_head.weight"):
        NumpyMiniGPT(params, config, VOCAB)


def test_gelu_matches_exact_erf() -> None:
    x = np.linspace(-8, 8, 4001, dtype=np.float32)
    expected = np.array(
        [0.5 * float(v) * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in x]
    )
    got = gelu(x)
    assert got.dtype == np.float32
    assert np.max(np.abs(got - expected)) <= 1e-6
