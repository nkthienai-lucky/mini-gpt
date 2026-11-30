"""Ensure repo root is importable regardless of how pytest is invoked.

Also skip collecting test modules whose imports need libraries that are not
installed, so the torch-free serving venv can run ``pytest`` unmodified.
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _missing(*modules: str) -> bool:
    return any(importlib.util.find_spec(name) is None for name in modules)


collect_ignore: list[str] = []

if _missing("torch"):
    collect_ignore += [
        "tests/test_data.py",
        "tests/test_model.py",
        "tests/test_sample.py",
        "tests/test_train.py",
        "tests/test_lora_gpu.py",
        # lora.qlora / lora.evaluate_lora import torch at module level.
        "tests/test_lora_train.py",
        "tests/test_lora_eval.py",
    ]

if _missing("regex"):
    collect_ignore += ["tests/test_bpe.py"]
