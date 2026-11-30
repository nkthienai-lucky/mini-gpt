"""Export the torch Mini-GPT checkpoint to a pickle-free float32 ``.npz``.

Run with the training venv (needs torch). The serving path loads the result with
``infer_np.load_weights`` and never imports torch.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from checkpoint import load_checkpoint  # noqa: E402
from infer_np import NumpyMiniGPT, load_weights, save_weights  # noqa: E402
from tokenizer import CharVocab  # noqa: E402

HF_REVISION = "d33c672c8dd52af308b1421f4dfef32157cdeba8"
SOURCE_SHA256 = "9069cede13d2bd0165e71970c59ad5490feb6d609ee488f1f7f81ae97d4d570f"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(checkpoint_path: Path, out_path: Path) -> str:
    """Convert ``checkpoint_path`` to ``out_path`` and return the file SHA-256."""
    actual = _sha256(checkpoint_path)
    if actual != SOURCE_SHA256:
        raise SystemExit(
            f"{checkpoint_path} has sha256 {actual}, expected {SOURCE_SHA256}"
        )
    model, tokenizer, metadata = load_checkpoint(checkpoint_path, torch.device("cpu"))
    params = {
        name: tensor.detach().cpu().numpy().astype(np.float32)
        for name, tensor in model.state_dict().items()
    }
    # Validates names and shapes, and drops anything that is not a parameter.
    ported = NumpyMiniGPT(params, metadata["config"], tokenizer.vocab_size)
    digest = save_weights(
        out_path,
        ported.params,
        metadata["config"],
        CharVocab(tokenizer.stoi),
        step=int(metadata["step"]),
        metrics=metadata["metrics"],
        source_revision=HF_REVISION,
        source_sha256=SOURCE_SHA256,
    )
    load_weights(out_path, expected_sha256=digest)  # round-trip check
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    digest = export(args.checkpoint, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
