"""NumPy-only inference for Mini-GPT (batch size 1, no torch dependency).

Mirrors ``model.MiniGPT`` line by line so a state dict trained with torch can be
served without importing torch. Parameter names match the torch ``state_dict``
exactly; linear weights are stored ``(out_features, in_features)``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from config import Config
from tokenizer import CharVocab


KVCache: TypeAlias = list[tuple[np.ndarray, np.ndarray]]

WEIGHTS_FORMAT_VERSION = 1
_META_KEY = "meta"

LAYER_NORM_EPS = 1e-5
_MASK_VALUE = np.finfo(np.float32).min

# Abramowitz & Stegun 7.1.26 coefficients (|error| <= 1.5e-7 on erf).
_ERF_P = 0.3275911
_ERF_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def _erf(x: np.ndarray) -> np.ndarray:
    """Float32 error function (no scipy; abs error about 1.5e-7)."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(_ERF_P) * ax)
    a1, a2, a3, a4, a5 = (np.float32(a) for a in _ERF_A)
    poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
    return (sign * (np.float32(1.0) - poly * np.exp(-ax * ax))).astype(np.float32)


def gelu(x: np.ndarray) -> np.ndarray:
    """Exact (erf-form) GELU, matching ``torch.nn.GELU()`` in float32."""
    x = np.asarray(x, dtype=np.float32)
    return (
        np.float32(0.5) * x * (np.float32(1.0) + _erf(x * np.float32(1.0 / math.sqrt(2.0))))
    ).astype(np.float32)


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    normed = centered / np.sqrt(variance + np.float32(LAYER_NORM_EPS))
    return (normed * weight + bias).astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    out = x @ weight.T
    return out if bias is None else out + bias


def sample_next(
    logits: np.ndarray,
    temperature: float,
    top_k: int | None,
    rng: np.random.Generator,
) -> int:
    """Pick the next token id from 1-D ``logits`` (mirrors ``_sample_next_token``)."""
    logits = np.asarray(logits, dtype=np.float32)
    if temperature <= 0:
        return int(np.argmax(logits))
    logits = logits / np.float32(temperature)
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be positive when provided")
        top_k = min(top_k, logits.shape[-1])
        threshold = np.partition(logits, logits.shape[-1] - top_k)[logits.shape[-1] - top_k]
        logits = np.where(logits < threshold, np.float32("-inf"), logits)
    probabilities = softmax(logits).astype(np.float64)
    probabilities /= probabilities.sum()
    return int(rng.choice(probabilities.shape[-1], p=probabilities))


def _expected_shapes(config: Config, vocab_size: int) -> dict[str, tuple[int, ...]]:
    c = config.n_embd
    shapes: dict[str, tuple[int, ...]] = {
        "token_embedding.weight": (vocab_size, c),
        "position_embedding.weight": (config.block_size, c),
        "final_norm.weight": (c,),
        "final_norm.bias": (c,),
        "lm_head.weight": (vocab_size, c),
    }
    for i in range(config.n_layer):
        prefix = f"blocks.{i}."
        for norm in ("ln_1", "ln_2"):
            shapes[f"{prefix}{norm}.weight"] = (c,)
            shapes[f"{prefix}{norm}.bias"] = (c,)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[f"{prefix}attention.{proj}.weight"] = (c, c)
            shapes[f"{prefix}attention.{proj}.bias"] = (c,)
        shapes[f"{prefix}mlp.fc_in.weight"] = (4 * c, c)
        shapes[f"{prefix}mlp.fc_in.bias"] = (4 * c,)
        shapes[f"{prefix}mlp.fc_out.weight"] = (c, 4 * c)
        shapes[f"{prefix}mlp.fc_out.bias"] = (c,)
    return shapes


class NumpyMiniGPT:
    """Forward pass and sampling for a Mini-GPT state dict, in float32 NumPy."""

    def __init__(
        self,
        params: Mapping[str, np.ndarray],
        config: Config,
        vocab_size: int,
    ) -> None:
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        shapes = _expected_shapes(config, vocab_size)
        missing = [name for name in shapes if name not in params]
        if missing:
            raise ValueError(f"missing parameters: {', '.join(missing)}")
        checked: dict[str, np.ndarray] = {}
        wrong: list[str] = []
        for name, shape in shapes.items():
            array = np.asarray(params[name])
            if array.shape != shape:
                wrong.append(f"{name} has shape {array.shape}, expected {shape}")
            else:
                checked[name] = np.ascontiguousarray(array, dtype=np.float32)
        if wrong:
            raise ValueError("wrong parameter shapes: " + "; ".join(wrong))
        self.params = checked
        self.config = config
        self.vocab_size = vocab_size
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

    @classmethod
    def random(cls, vocab_size: int, config: Config, seed: int = 0) -> NumpyMiniGPT:
        """Randomly initialised model (N(0, 0.02) weights) for tests."""
        rng = np.random.default_rng(seed)
        params: dict[str, np.ndarray] = {}
        for name, shape in _expected_shapes(config, vocab_size).items():
            if name.endswith("norm.weight") or name.endswith(("ln_1.weight", "ln_2.weight")):
                params[name] = np.ones(shape, dtype=np.float32)
            elif name.endswith(".bias"):
                params[name] = np.zeros(shape, dtype=np.float32)
            else:
                params[name] = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        return cls(params, config, vocab_size)

    def _attention(
        self,
        x: np.ndarray,
        prefix: str,
        layer_cache: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        p = self.params
        seq_len = x.shape[0]

        def split(t: np.ndarray) -> np.ndarray:
            return t.reshape(seq_len, self.n_head, self.head_dim).transpose(1, 0, 2)

        q = split(linear(x, p[f"{prefix}q_proj.weight"], p[f"{prefix}q_proj.bias"]))
        k = split(linear(x, p[f"{prefix}k_proj.weight"], p[f"{prefix}k_proj.bias"]))
        v = split(linear(x, p[f"{prefix}v_proj.weight"], p[f"{prefix}v_proj.bias"]))
        past_len = 0
        if layer_cache is not None:
            past_k, past_v = layer_cache
            past_len = past_k.shape[1]
            k = np.concatenate((past_k, k), axis=1)
            v = np.concatenate((past_v, v), axis=1)

        scores = q @ k.transpose(0, 2, 1) / np.float32(math.sqrt(self.head_dim))
        query_positions = past_len + np.arange(seq_len)
        key_positions = np.arange(k.shape[1])
        causal_mask = key_positions[None, :] <= query_positions[:, None]
        scores = np.where(causal_mask, scores, _MASK_VALUE)
        weights = softmax(scores)
        merged = (weights @ v).transpose(1, 0, 2).reshape(seq_len, -1)
        output = linear(merged, p[f"{prefix}out_proj.weight"], p[f"{prefix}out_proj.bias"])
        return output.astype(np.float32), (k, v)

    def forward(
        self,
        ids: Sequence[int],
        cache: KVCache | None = None,
    ) -> tuple[np.ndarray, KVCache]:
        """Return ``(logits (len(ids), vocab), new_cache)``."""
        config = self.config
        if len(ids) == 0:
            raise ValueError("ids must contain at least one token")
        token_ids = np.asarray(ids, dtype=np.int64)
        if token_ids.ndim != 1:
            raise ValueError("ids must be a flat sequence of token ids")
        if token_ids.min() < 0 or token_ids.max() >= self.vocab_size:
            raise ValueError("token id out of range for vocabulary")
        if cache is not None and len(cache) != config.n_layer:
            raise ValueError("KV cache must contain one entry per Transformer block")
        past_len = 0 if cache is None else cache[0][0].shape[1]
        if past_len + len(token_ids) > config.block_size:
            raise ValueError("sequence plus KV cache exceeds model block_size")

        p = self.params
        positions = np.arange(past_len, past_len + len(token_ids))
        x = p["token_embedding.weight"][token_ids] + p["position_embedding.weight"][positions]
        new_cache: KVCache = []
        for layer in range(config.n_layer):
            prefix = f"blocks.{layer}."
            normed = layer_norm(x, p[f"{prefix}ln_1.weight"], p[f"{prefix}ln_1.bias"])
            attn_out, layer_kv = self._attention(
                normed,
                f"{prefix}attention.",
                None if cache is None else cache[layer],
            )
            new_cache.append(layer_kv)
            x = x + attn_out
            normed = layer_norm(x, p[f"{prefix}ln_2.weight"], p[f"{prefix}ln_2.bias"])
            hidden = gelu(
                linear(normed, p[f"{prefix}mlp.fc_in.weight"], p[f"{prefix}mlp.fc_in.bias"])
            )
            x = x + linear(
                hidden, p[f"{prefix}mlp.fc_out.weight"], p[f"{prefix}mlp.fc_out.bias"]
            )

        x = layer_norm(x, p["final_norm.weight"], p["final_norm.bias"])
        logits = linear(x, p["lm_head.weight"])
        return logits.astype(np.float32), new_cache

    def generate(
        self,
        ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        use_kv_cache: bool,
        rng: np.random.Generator,
    ) -> list[int]:
        """Return the prompt followed by ``max_new_tokens`` sampled tokens."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if len(ids) + max_new_tokens > self.config.block_size:
            raise ValueError("generation would exceed model block_size")
        output = [int(i) for i in ids]
        if max_new_tokens == 0:
            return output

        if use_kv_cache:
            logits, cache = self.forward(output)
            for step in range(max_new_tokens):
                token = sample_next(logits[-1], temperature, top_k, rng)
                output.append(token)
                if step + 1 < max_new_tokens:
                    logits, cache = self.forward([token], cache)
            return output

        for _ in range(max_new_tokens):
            logits, _ = self.forward(output)
            output.append(sample_next(logits[-1], temperature, top_k, rng))
        return output


def save_weights(
    path: Path,
    params: Mapping[str, np.ndarray],
    config: Config,
    vocab: CharVocab,
    *,
    step: int,
    metrics: dict[str, Any],
    source_revision: str,
    source_sha256: str,
) -> str:
    """Write a pickle-free ``.npz`` and return the SHA-256 of the written file.

    Tensors are stored as float32 under their torch ``state_dict`` names; all
    metadata is one JSON string in the 0-d unicode array ``meta``.
    """
    if _META_KEY in params:
        raise ValueError(f"parameter name {_META_KEY!r} is reserved")
    meta = {
        "format_version": WEIGHTS_FORMAT_VERSION,
        "config": dict(vars(config)),
        "vocab_size": vocab.vocab_size,
        "stoi": vocab.stoi,
        "step": step,
        "metrics": metrics,
        "source_revision": source_revision,
        "source_sha256": source_sha256,
    }
    arrays = {
        name: np.ascontiguousarray(tensor, dtype=np.float32)
        for name, tensor in params.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write via a file object so numpy does not append ".npz" to the name.
    with path.open("wb") as handle:
        np.savez(handle, **{_META_KEY: np.array(json.dumps(meta))}, **arrays)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_weights(
    path: Path,
    expected_sha256: str | None = None,
) -> tuple[NumpyMiniGPT, CharVocab, dict[str, Any]]:
    """Load and fully validate a ``.npz`` written by :func:`save_weights`.

    The whole file is read and checked on call (pickle disabled), so a bad
    file fails at startup rather than on the first request. Raises
    ``FileNotFoundError`` for a missing file and ``ValueError`` for a hash
    mismatch, a corrupt archive, non-float32 tensors, an unsupported
    ``format_version``, a non-``.npz`` file or an inconsistent vocabulary
    (``stoi`` must map to exactly ``0..vocab_size-1``).
    """
    path = Path(path)
    raw = path.read_bytes()  # FileNotFoundError propagates.
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256.lower():
        raise ValueError(
            f"weights file {path} has sha256 {actual}, expected {expected_sha256}"
        )
    try:
        loaded = np.load(io.BytesIO(raw), allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):  # raw .npy
            raise ValueError(f"weights file {path} is not a .npz archive")
        with loaded as archive:
            if _META_KEY not in archive.files:
                raise ValueError(f"weights file {path} has no {_META_KEY!r} entry")
            meta_array = archive[_META_KEY]
            if meta_array.ndim != 0 or meta_array.dtype.kind != "U":
                raise ValueError(f"{_META_KEY!r} in {path} must be a 0-d string array")
            params: dict[str, np.ndarray] = {}
            for name in archive.files:
                if name == _META_KEY:
                    continue
                tensor = archive[name]
                if tensor.dtype != np.float32:
                    raise ValueError(
                        f"tensor {name!r} in {path} has dtype {tensor.dtype}, "
                        "expected float32"
                    )
                params[name] = tensor
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError(f"weights file {path} is not a valid .npz archive: {exc}") from exc

    try:
        meta = json.loads(str(meta_array))
        version = meta["format_version"]
        if version != WEIGHTS_FORMAT_VERSION:
            raise ValueError(
                f"unsupported weights format_version {version!r}, "
                f"expected {WEIGHTS_FORMAT_VERSION}"
            )
        config = Config(**meta["config"])
        raw_stoi = meta["stoi"]
        if not all(
            isinstance(index, int) and not isinstance(index, bool)
            for index in raw_stoi.values()
        ):
            raise ValueError("stoi indices must be integers")
        stoi = {str(char): index for char, index in raw_stoi.items()}
        vocab_size = int(meta["vocab_size"])
        if sorted(stoi.values()) != list(range(len(stoi))):
            raise ValueError(
                "stoi indices must be exactly 0..vocab_size-1 without gaps or duplicates"
            )
        if vocab_size != len(stoi):
            raise ValueError(
                f"vocab_size {vocab_size} does not match stoi with {len(stoi)} entries"
            )
        metadata = {
            "step": int(meta["step"]),
            "metrics": dict(meta["metrics"]),
            "config": config,
            "source_revision": str(meta["source_revision"]),
            "source_sha256": str(meta["source_sha256"]),
        }
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed metadata in weights file {path}: {exc!r}") from exc

    model = NumpyMiniGPT(params, config, vocab_size)
    return model, CharVocab(stoi), metadata
