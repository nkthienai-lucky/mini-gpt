"""Framework-free generation logic for the web demo."""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

from data import CharTokenizer
from model import MiniGPT

DEFAULT_PROMPT = "ROMEO:"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "shakespeare.pt"
DEFAULT_RESERVED = 32
DEFAULT_SEED = 1337
DEFAULT_TEMPERATURE = 0.8
MAX_TEMPERATURE = 2.0
# Raw prompt characters kept before sanitizing; far above any useful prompt
# for a 128-token context, but bounds the per-request work on a public API.
MAX_PROMPT_CHARS = 4096
HF_REPO_ID = "Thienpkae/mini-gpt-shakespeare"
HF_FILENAME = "shakespeare.pt"
# Hub commit of the verified 5,000-step checkpoint (step 5000, best val loss
# 1.6075, greedy "ROMEO:" -> "I will not the sent of the sent of the seems").
# Pinned so a later push to the Hub repo cannot silently change the demo.
# MINIGPT_CHECKPOINT_REVISION overrides it (use "main" to follow the branch).
HF_REVISION = "d33c672c8dd52af308b1421f4dfef32157cdeba8"


def hf_hub_download(
    repo_id: str, filename: str, local_dir: Path, revision: str | None = None
) -> Path:  # pragma: no cover - thin wrapper
    from huggingface_hub import hf_hub_download as _download

    return Path(
        _download(
            repo_id=repo_id, filename=filename, local_dir=local_dir, revision=revision
        )
    )


def sanitize_prompt(tokenizer: CharTokenizer, prompt: str) -> str:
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
    would otherwise crash ``range``/``torch.topk``/``manual_seed``.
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
    k = int(as_float(top_k, 0.0))
    seed_value = (
        int(seed) if isinstance(seed, int) else int(as_float(seed, DEFAULT_SEED))
    )
    return text, tokens, temp, (k if k > 0 else None), seed_value % (2**63)


def generate_demo(
    model: MiniGPT,
    tokenizer: CharTokenizer,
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
    prompt_ids = tokenizer.encode(cleaned).unsqueeze(0)
    generator = torch.Generator(device=prompt_ids.device).manual_seed(seed)
    generated = model.generate(
        prompt_ids,
        max_new_tokens=budget,
        temperature=temperature,
        top_k=top_k,
        use_kv_cache=use_kv_cache,
        generator=generator,
    )
    return tokenizer.decode(generated[0])


def resolve_checkpoint() -> Path:
    """Resolve the demo checkpoint: env override first, then the repo default."""
    override = os.environ.get("MINIGPT_CHECKPOINT")
    if override:
        return Path(override)
    return DEFAULT_CHECKPOINT


def resolve_revision() -> str:
    """Hub revision to download: env override first, then the pinned commit."""
    return os.environ.get("MINIGPT_CHECKPOINT_REVISION") or HF_REVISION


def ensure_checkpoint(path: Path | None = None) -> Path:
    """Return a readable checkpoint path, downloading from the HF Hub if missing."""
    path = path or resolve_checkpoint()
    if path.is_file():
        return path
    downloaded = hf_hub_download(
        HF_REPO_ID,
        HF_FILENAME,
        path.parent,
        revision=resolve_revision(),
    )
    if not downloaded.is_file():
        raise FileNotFoundError(f"checkpoint not found locally or on the Hub: {path}")
    return downloaded
