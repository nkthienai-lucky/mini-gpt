"""Gradio components hardened for the public ``/generate`` API."""

from __future__ import annotations

import math

import gradio as gr


class LenientSlider(gr.Slider):
    """A slider that never rejects raw API values during preprocessing.

    ``gr.Slider.preprocess`` raises on ``None`` (e.g. ``top_k=None`` from
    ``gradio_client``) and on out-of-range numbers *before* the event handler
    runs, so ``webapp.normalize_inputs`` never gets a chance to sanitize them.
    Here ``None``/non-numeric/non-finite values pass through as ``None`` (the
    handler applies its defaults) and numbers are clamped to the slider range.
    """

    def preprocess(self, payload: object) -> float | None:  # type: ignore[override]
        try:
            value = float(payload)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        value = min(max(value, self.minimum), self.maximum)
        return super().preprocess(value)
