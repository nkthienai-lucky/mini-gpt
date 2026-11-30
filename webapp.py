"""Framework-free generation logic for the web demo (numpy, no torch)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

# Re-exported for backward compatibility: Render's build command runs
# ``from webapp import ensure_checkpoint`` and notebooks import HF_REVISION.
from hub import HF_REVISION, ensure_checkpoint, resolve_checkpoint  # noqa: F401
from infer_np import NumpyMiniGPT
from tokenizer import CharVocab

DEFAULT_PROMPT = "ROMEO:"
DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parent / "weights" / "shakespeare-step5000.npz"
)
# SHA-256 of the committed weights file; verified at startup by load_weights.
WEIGHTS_SHA256 = "8b560b22dce7cda2f0e24a3d1b245f1650f87afc716872317780aba7368bd1b6"
DEFAULT_RESERVED = 32
DEFAULT_SEED = 1337
DEFAULT_TEMPERATURE = 0.8
MAX_TEMPERATURE = 2.0
# Temperatures below this are treated as greedy: dividing logits by a tiny
# positive value (e.g. 1e-40) overflows float32 to inf/NaN.
MIN_TEMPERATURE = 1e-6
# Raw prompt characters kept before sanitizing; far above any useful prompt
# for a 128-token context, but bounds the per-request work on a public API.
MAX_PROMPT_CHARS = 4096


def resolve_weights() -> tuple[Path, str | None]:
    """Weights file and expected SHA-256 (``None`` when overridden by env)."""
    override = os.environ.get("MINIGPT_WEIGHTS")
    if override:
        return Path(override), None
    return DEFAULT_WEIGHTS, WEIGHTS_SHA256


def sanitize_prompt(tokenizer: CharVocab, prompt: str) -> str:
    """Drop every character the character-level vocabulary cannot encode."""
    return "".join(char for char in prompt if char in tokenizer.stoi)


def fit_to_context(prompt: str, block_size: int, reserved: int = DEFAULT_RESERVED) -> str:
    """Keep the tail of the prompt so prompt + reserved tokens fit the context."""
    budget = max(block_size - reserved, 0)
    if len(prompt) <= budget:
        return prompt
    # explicit slice: prompt[-0:] would return the whole prompt when budget == 0
    return prompt[len(prompt) - budget :]


def available_new_tokens(prompt_length: int, block_size: int) -> int:
    return max(block_size - prompt_length, 0)


def normalize_inputs(
    prompt: object,
    max_new_tokens: object,
    temperature: object,
    top_k: object,
    seed: object,
) -> tuple[str, int, float, int | None, int]:
    """Coerce raw UI/API values into safe generation arguments.

    The Gradio ``/generate`` endpoint is public: callers can send floats
    (``8.5``), ``null`` (a cleared Seed box), NaN or huge integers, which
    would otherwise crash ``range``/``top_k``/``default_rng``.
    """
    text = prompt if isinstance(prompt, str) else ""
    text = text[-MAX_PROMPT_CHARS:]

    def as_float(value: object, default: float) -> float:
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        return number if math.isfinite(number) else default

    tokens = max(int(as_float(max_new_tokens, 0.0)), 0)
    temp = min(max(as_float(temperature, DEFAULT_TEMPERATURE), 0.0), MAX_TEMPERATURE)
    if temp < MIN_TEMPERATURE:
        temp = 0.0
    k = int(as_float(top_k, 0.0))
    seed_value = (
        int(seed) if isinstance(seed, int) else int(as_float(seed, DEFAULT_SEED))
    )
    return text, tokens, temp, (k if k > 0 else None), seed_value % (2**63)


def generate_demo(
    model: NumpyMiniGPT,
    tokenizer: CharVocab,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    use_kv_cache: bool,
    seed: int,
) -> str:
    """Generate text from a user prompt, never raising on unknown characters."""
    prompt, max_new_tokens, temperature, top_k, seed = normalize_inputs(
        prompt, max_new_tokens, temperature, top_k, seed
    )
    block_size = model.config.block_size
    cleaned = sanitize_prompt(tokenizer, prompt)
    if not cleaned:
        cleaned = DEFAULT_PROMPT
    cleaned = fit_to_context(cleaned, block_size)
    budget = min(max_new_tokens, available_new_tokens(len(cleaned), block_size))
    generated = model.generate(
        tokenizer.encode_ids(cleaned),
        max_new_tokens=budget,
        temperature=temperature,
        top_k=top_k,
        use_kv_cache=use_kv_cache,
        rng=np.random.default_rng(seed),
    )
    return tokenizer.decode(generated)
