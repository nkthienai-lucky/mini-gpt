"""Safe ``.npz`` weight export/load (no torch required)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from config import Config
from infer_np import NumpyMiniGPT, load_weights, save_weights
from tokenizer import CharVocab


CONFIG = Config(block_size=16, n_layer=2, n_head=2, n_embd=8)
VOCAB = CharVocab({ch: i for i, ch in enumerate("\nabcdefgh")})
SOURCE_SHA = "ab" * 32
REVISION = "rev123"


def _model() -> NumpyMiniGPT:
    return NumpyMiniGPT.random(VOCAB.vocab_size, CONFIG, seed=3)


def _save(path: Path, model: NumpyMiniGPT | None = None) -> str:
    model = model or _model()
    return save_weights(
        path,
        model.params,
        CONFIG,
        VOCAB,
        step=42,
        metrics={"val_loss": 1.5, "note": "x"},
        source_revision=REVISION,
        source_sha256=SOURCE_SHA,
    )


def _meta(**overrides: object) -> np.ndarray:
    meta = {
        "format_version": 1,
        "config": dict(vars(CONFIG)),
        "vocab_size": VOCAB.vocab_size,
        "stoi": VOCAB.stoi,
        "step": 1,
        "metrics": {},
        "source_revision": REVISION,
        "source_sha256": SOURCE_SHA,
    }
    meta.update(overrides)
    return np.array(json.dumps(meta))


def test_round_trip_preserves_everything(tmp_path: Path) -> None:
    model = _model()
    path = tmp_path / "w.npz"
    digest = _save(path, model)
    loaded, vocab, metadata = load_weights(path, expected_sha256=digest)
    assert set(loaded.params) == set(model.params)
    for name, tensor in model.params.items():
        assert loaded.params[name].dtype == np.float32
        np.testing.assert_array_equal(loaded.params[name], tensor)
    assert vocab.stoi == VOCAB.stoi
    assert metadata == {
        "step": 42,
        "metrics": {"val_loss": 1.5, "note": "x"},
        "config": CONFIG,
        "source_revision": REVISION,
        "source_sha256": SOURCE_SHA,
    }
    ids = [1, 2, 3]
    np.testing.assert_array_equal(loaded.forward(ids)[0], model.forward(ids)[0])


def test_save_returns_sha256_of_written_file(tmp_path: Path) -> None:
    path = tmp_path / "w.npz"
    digest = _save(path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_save_coerces_float64_to_float32(tmp_path: Path) -> None:
    model = _model()
    params = {k: v.astype(np.float64) for k, v in model.params.items()}
    path = tmp_path / "w.npz"
    save_weights(
        path,
        params,
        CONFIG,
        VOCAB,
        step=1,
        metrics={},
        source_revision=REVISION,
        source_sha256=SOURCE_SHA,
    )
    loaded, _, _ = load_weights(path)
    assert all(t.dtype == np.float32 for t in loaded.params.values())


def test_wrong_sha256_names_both_hashes(tmp_path: Path) -> None:
    path = tmp_path / "w.npz"
    digest = _save(path)
    wrong = "0" * 64
    with pytest.raises(ValueError) as info:
        load_weights(path, expected_sha256=wrong)
    assert wrong in str(info.value) and digest in str(info.value)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_weights(tmp_path / "nope.npz")


def test_object_array_is_rejected_without_pickle(tmp_path: Path) -> None:
    path = tmp_path / "evil.npz"
    with path.open("wb") as handle:
        np.savez(handle, x=np.array([{}], dtype=object), meta=_meta())
    with pytest.raises(ValueError):
        load_weights(path)


def test_non_float32_tensor_is_rejected(tmp_path: Path) -> None:
    arrays = dict(_model().params)
    arrays["lm_head.weight"] = arrays["lm_head.weight"].astype(np.float64)
    path = tmp_path / "f64.npz"
    with path.open("wb") as handle:
        np.savez(handle, meta=_meta(), **arrays)
    with pytest.raises(ValueError, match="float32"):
        load_weights(path)


def test_wrong_format_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "v2.npz"
    with path.open("wb") as handle:
        np.savez(handle, meta=_meta(format_version=2), **_model().params)
    with pytest.raises(ValueError, match="format"):
        load_weights(path)


def test_vocab_size_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "vocab.npz"
    with path.open("wb") as handle:
        np.savez(handle, meta=_meta(vocab_size=VOCAB.vocab_size + 1), **_model().params)
    with pytest.raises(ValueError, match="vocab_size"):
        load_weights(path)


def test_missing_meta_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nometa.npz"
    with path.open("wb") as handle:
        np.savez(handle, **_model().params)
    with pytest.raises(ValueError, match="meta"):
        load_weights(path)


def test_not_an_npz_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "junk.npz"
    path.write_bytes(b"not a zip file")
    with pytest.raises(ValueError):
        load_weights(path)


def test_stoi_with_gap_is_rejected(tmp_path: Path) -> None:
    stoi = dict(VOCAB.stoi)
    stoi["h"] = 1000  # keeps the count, leaves a gap and a missing index
    path = tmp_path / "gap.npz"
    with path.open("wb") as handle:
        np.savez(handle, meta=_meta(stoi=stoi), **_model().params)
    with pytest.raises(ValueError, match="stoi"):
        load_weights(path)


def test_stoi_with_duplicate_index_is_rejected(tmp_path: Path) -> None:
    stoi = dict(VOCAB.stoi)
    stoi["h"] = stoi["a"]
    path = tmp_path / "dup.npz"
    with path.open("wb") as handle:
        np.savez(handle, meta=_meta(stoi=stoi), **_model().params)
    with pytest.raises(ValueError, match="stoi"):
        load_weights(path)


def test_save_weights_with_bad_stoi_fails_to_load(tmp_path: Path) -> None:
    stoi = dict(VOCAB.stoi)
    stoi["h"] = 1000
    model = _model()
    path = tmp_path / "bad.npz"
    save_weights(
        path,
        model.params,
        CONFIG,
        CharVocab(stoi),
        step=1,
        metrics={},
        source_revision=REVISION,
        source_sha256=SOURCE_SHA,
    )
    with pytest.raises(ValueError, match="stoi"):
        load_weights(path)


def test_raw_npy_is_rejected_with_value_error(tmp_path: Path) -> None:
    path = tmp_path / "raw.npz"
    with path.open("wb") as handle:
        np.save(handle, np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        load_weights(path)
