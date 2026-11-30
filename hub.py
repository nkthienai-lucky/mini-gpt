"""Hugging Face Hub download of the original PyTorch ``.pt`` checkpoint.

Kept torch-free: ``huggingface_hub`` is imported lazily, so importing this
module (or ``webapp``, which re-exports it) never pulls in a heavy dependency.
The numpy demo serves ``weights/*.npz``; this path exists for exporting new
weights and for the build command of an already-created Render service.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "shakespeare.pt"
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
