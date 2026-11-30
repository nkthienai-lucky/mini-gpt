import math

import pytest

pytest.importorskip("gradio")

from gradio_components import LenientSlider  # noqa: E402
from webapp import normalize_inputs  # noqa: E402


def make_top_k_slider() -> LenientSlider:
    return LenientSlider(minimum=0, maximum=65, value=50, step=1, render=False)


@pytest.mark.parametrize("payload", [None, "abc", math.nan, math.inf, [1]])
def test_lenient_slider_passes_invalid_values_through_as_none(payload):
    assert make_top_k_slider().preprocess(payload) is None


def test_lenient_slider_clamps_out_of_range_values():
    slider = make_top_k_slider()

    assert slider.preprocess(1000) == 65
    assert slider.preprocess(-5) == 0
    assert slider.preprocess(12) == 12


def test_null_top_k_from_the_api_reaches_the_handler_as_off():
    raw_top_k = make_top_k_slider().preprocess(None)

    _, _, _, top_k, _ = normalize_inputs("ROMEO:", 8, 0.0, raw_top_k, 1)

    assert top_k is None


def test_plain_gradio_slider_still_rejects_none():
    # Documents why LenientSlider exists; if Gradio stops raising, this
    # override can be dropped.
    import gradio as gr

    with pytest.raises(Exception):
        gr.Slider(minimum=0, maximum=65, value=50, render=False).preprocess(None)
