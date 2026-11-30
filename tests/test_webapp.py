"""Tests for the web demo logic (UI-framework free)."""

import pytest

from config import Config
from infer_np import NumpyMiniGPT, load_weights
from tokenizer import CharVocab
from webapp import (
    DEFAULT_PROMPT,
    DEFAULT_WEIGHTS,
    WEIGHTS_SHA256,
    available_new_tokens,
    fit_to_context,
    generate_demo,
    resolve_weights,
    sanitize_prompt,
)


def make_tokenizer() -> CharVocab:
    return CharVocab.from_text("ROMEO:\nabcdefghijklmnopqrstuvwxyz ,.")


def make_model(vocab: CharVocab) -> NumpyMiniGPT:
    config = Config(block_size=128, n_layer=2, n_head=2, n_embd=32)
    return NumpyMiniGPT.random(vocab.vocab_size, config, seed=0)


def test_sanitize_prompt_removes_unknown_characters():
    tokenizer = make_tokenizer()

    cleaned = sanitize_prompt(tokenizer, "Xin chào, ROMEO:")

    assert set(cleaned) <= set(tokenizer.stoi)
    assert cleaned == "in cho, ROMEO:"


def test_sanitize_prompt_keeps_fully_known_text_unchanged():
    tokenizer = make_tokenizer()

    assert sanitize_prompt(tokenizer, "ROMEO: the king, first citizen.") == (
        "ROMEO: the king, first citizen."
    )


def test_sanitize_prompt_can_return_empty_string():
    tokenizer = make_tokenizer()

    assert sanitize_prompt(tokenizer, "日本語") == ""


def test_fit_to_context_keeps_prompt_within_limit():
    assert fit_to_context("ROMEO:", 128) == "ROMEO:"
    assert fit_to_context("a" * 96, 128, reserved=32) == "a" * 96


def test_fit_to_context_zero_budget_returns_empty():
    assert fit_to_context("abc", 32, reserved=32) == ""
    assert fit_to_context("abc", 10, reserved=32) == ""


def test_fit_to_context_truncates_long_prompts_to_the_tail():
    prompt = "abcdefghij" * 30

    fitted = fit_to_context(prompt, 128, reserved=32)

    assert len(fitted) == 96
    assert fitted == prompt[-96:]


def test_available_new_tokens_is_context_minus_prompt():
    assert available_new_tokens(6, 128) == 122
    assert available_new_tokens(1, 128) == 127


def test_generate_demo_returns_prompt_with_continuation():
    tokenizer = make_tokenizer()
    model = make_model(tokenizer)

    output = generate_demo(
        model, tokenizer, "ROMEO:", 10, 0.0, None, use_kv_cache=True, seed=1
    )

    assert output.startswith("ROMEO:")
    assert len(output) > len("ROMEO:")


def test_generate_demo_is_deterministic_for_same_seed():
    tokenizer = make_tokenizer()
    model = make_model(tokenizer)

    first = generate_demo(
        model, tokenizer, "the king", 20, 0.8, 5, use_kv_cache=True, seed=7
    )
    second = generate_demo(
        model, tokenizer, "the king", 20, 0.8, 5, use_kv_cache=True, seed=7
    )

    assert first == second


def test_generate_demo_falls_back_to_default_prompt_when_unknown():
    tokenizer = make_tokenizer()
    model = make_model(tokenizer)

    output = generate_demo(
        model, tokenizer, "日本語", 5, 0.0, None, use_kv_cache=True, seed=1
    )

    assert output.startswith(DEFAULT_PROMPT)


def test_generate_demo_caps_new_tokens_to_context():
    tokenizer = make_tokenizer()
    model = make_model(tokenizer)
    prompt = "a" * 120

    output = generate_demo(
        model, tokenizer, prompt, 50, 0.0, None, use_kv_cache=True, seed=3
    )

    assert len(output) == 128


def test_generate_demo_accepts_unicode_without_raising():
    tokenizer = make_tokenizer()
    model = make_model(tokenizer)

    output = generate_demo(
        model, tokenizer, "🤖 Xin chào, ROMEO:", 8, 0.8, 10, use_kv_cache=True, seed=9
    )

    assert isinstance(output, str)
    assert output


@pytest.mark.parametrize(
    "prompt, max_new_tokens, temperature, top_k, seed",
    [
        ("ROMEO:", 8.5, 0.8, 5, 1),  # float token count from the API
        ("ROMEO:", 8.0, 0.8, 5.0, 1),  # float top-k
        ("ROMEO:", 8, 0.8, 5, None),  # cleared Seed box sends null
        ("ROMEO:", 8, 0.8, 5, 10**30),  # seed beyond int64
        ("ROMEO:", 8, 0.8, 5, 2**63 - 1),  # largest seed default_rng accepts
        ("ROMEO:", 8, 1e-40, 5, 1),  # subnormal temperature: logits/temp -> inf
        ("ROMEO:", 8, 5e-324, 5, 1),  # smallest positive float
        ("ROMEO:", -3, 0.8, 5, 1),  # negative token count
        ("ROMEO:", 8, float("nan"), 5, 1),  # NaN temperature
        ("ROMEO:", 8, 0.8, None, 1),  # null top-k
        (None, 8, 0.8, 5, 1),  # null prompt
    ],
)
def test_generate_demo_survives_malformed_api_inputs(
    prompt, max_new_tokens, temperature, top_k, seed
):
    tokenizer = make_tokenizer()
    model = make_model(tokenizer)

    output = generate_demo(
        model, tokenizer, prompt, max_new_tokens, temperature, top_k,
        use_kv_cache=True, seed=seed,
    )

    assert isinstance(output, str)
    assert output


def test_normalize_inputs_bounds_values():
    from webapp import MAX_PROMPT_CHARS, MAX_TEMPERATURE, normalize_inputs

    text, tokens, temperature, top_k, seed = normalize_inputs(
        "x" * (MAX_PROMPT_CHARS + 10) + "END", 8.9, 99.0, 0, -1
    )

    assert len(text) == MAX_PROMPT_CHARS
    assert text.endswith("END")
    assert tokens == 8
    assert temperature == MAX_TEMPERATURE
    assert top_k is None
    assert 0 <= seed < 2**63


def test_resolve_weights_default_has_hash(monkeypatch):
    monkeypatch.delenv("MINIGPT_WEIGHTS", raising=False)

    assert resolve_weights() == (DEFAULT_WEIGHTS, WEIGHTS_SHA256)
    assert DEFAULT_WEIGHTS.name == "shakespeare-step5000.npz"
    assert len(WEIGHTS_SHA256) == 64


def test_resolve_weights_env_override_skips_hash(tmp_path, monkeypatch):
    custom = tmp_path / "custom.npz"
    monkeypatch.setenv("MINIGPT_WEIGHTS", str(custom))

    assert resolve_weights() == (custom, None)


def test_default_weights_load_with_pinned_hash():
    model, vocab, metadata = load_weights(DEFAULT_WEIGHTS, WEIGHTS_SHA256)

    assert metadata["step"] == 5000
    assert vocab.vocab_size == model.vocab_size
    output = generate_demo(
        model, vocab, "ROMEO:", 8, 0.0, None, use_kv_cache=True, seed=1
    )
    assert output.startswith("ROMEO:")
    assert len(output) == len("ROMEO:") + 8
