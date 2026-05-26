"""Tests para chess_vision.ui.hud (parte no gráfica + smoke tests)."""

from __future__ import annotations

import numpy as np
import pytest

from chess_vision.ui.hud import _square_center_px, draw_move_arrow


# ---------- _square_center_px ----------

def test_a8_top_left_quadrant() -> None:
    cx, cy = _square_center_px("a8", 640)
    assert cx == 40 and cy == 40  # primera celda → centro en (40, 40)


def test_h1_bottom_right_quadrant() -> None:
    cx, cy = _square_center_px("h1", 640)
    assert cx == 600 and cy == 600  # última celda → centro en (600, 600)


def test_e4_center() -> None:
    cell = 640 / 8.0
    cx, cy = _square_center_px("e4", 640)
    # file_i=4, rank_from_top = 8 - 4 = 4
    assert cx == int((4 + 0.5) * cell)
    assert cy == int((4 + 0.5) * cell)


@pytest.mark.parametrize("bad", ["", "x", "z9", "a9", "i1", "a0", "a", "abc"])
def test_invalid_square_returns_none(bad: str) -> None:
    assert _square_center_px(bad, 640) is None


# ---------- draw_move_arrow ----------

def _blank(size: int = 320) -> np.ndarray:
    return np.zeros((size, size, 3), dtype=np.uint8)


def test_draw_move_arrow_modifies_image() -> None:
    img = _blank()
    draw_move_arrow(img, "e2e4")
    # Algún píxel debe haber dejado de ser negro
    assert img.sum() > 0


def test_draw_move_arrow_promotion_uci() -> None:
    img = _blank()
    draw_move_arrow(img, "e7e8q")  # promoción UCI: solo lee primeros 4 chars
    assert img.sum() > 0


def test_draw_move_arrow_invalid_silent() -> None:
    img = _blank()
    draw_move_arrow(img, "")
    draw_move_arrow(img, "abc")
    draw_move_arrow(img, "(none)")
    draw_move_arrow(img, "z1z2")
    # Imagen sigue intacta
    assert img.sum() == 0


def test_draw_move_arrow_uses_color_argument() -> None:
    img = _blank()
    draw_move_arrow(img, "a1a8", color=(255, 0, 0))
    # Debe haber píxeles azules (BGR canal 0)
    assert img[:, :, 0].sum() > 0
    assert img[:, :, 1].sum() == 0  # nada de verde
