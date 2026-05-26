"""Tests para chess_vision.vision.geometry."""

from __future__ import annotations

import numpy as np
import pytest

from chess_vision.vision.geometry import (
    CornerSelector,
    compute_homography,
    order_corners_tl_tr_br_bl,
    square_from_xy,
    try_detect_corners,
    warp_board,
)


# ---------- square_from_xy ----------

@pytest.mark.parametrize("board_size", [640, 800])
def test_top_left_is_a8(board_size: int) -> None:
    assert square_from_xy(0, 0, board_size) == "a8"


@pytest.mark.parametrize("board_size", [640, 800])
def test_bottom_left_is_a1(board_size: int) -> None:
    cell = board_size / 8.0
    # Punto cerca de la esquina inferior izquierda, dentro del último rango
    assert square_from_xy(cell * 0.5, cell * 7.5, board_size) == "a1"


def test_bottom_right_is_h1() -> None:
    assert square_from_xy(639, 639, 640) == "h1"


def test_top_right_is_h8() -> None:
    assert square_from_xy(639, 0, 640) == "h8"


def test_center_of_e4() -> None:
    """e4 = file 4 (0-indexed), rank 4. En coordenadas de imagen,
    rank 4 está en la fila 4 desde abajo, o 4 desde arriba (índice 4)."""
    cell = 640 / 8.0
    cx = cell * 4 + cell / 2  # centro horizontal de la columna 'e' (file_i=4)
    cy = cell * 4 + cell / 2  # centro vertical de la fila desde arriba 4 -> rank 8-4=4
    assert square_from_xy(cx, cy, 640) == "e4"


def test_out_of_bounds_returns_none() -> None:
    assert square_from_xy(-1, 0, 640) is None
    assert square_from_xy(0, -1, 640) is None
    assert square_from_xy(640, 0, 640) is None
    assert square_from_xy(0, 640, 640) is None


def test_all_64_squares_are_reachable() -> None:
    """Centro de cada celda debe mapear a una casilla válida y única."""
    cell = 640 / 8.0
    seen: set[str] = set()
    for fy in range(8):
        for fx in range(8):
            cx = fx * cell + cell / 2
            cy = fy * cell + cell / 2
            sq = square_from_xy(cx, cy, 640)
            assert sq is not None
            seen.add(sq)
    assert len(seen) == 64


# ---------- compute_homography ----------

def test_compute_homography_wrong_count_raises() -> None:
    with pytest.raises(ValueError):
        compute_homography([(0, 0), (10, 0), (10, 10)], 100)


def test_compute_homography_identity_when_corners_match_destination() -> None:
    """Si las esquinas src coinciden con dst, H ≈ identidad."""
    size = 100
    corners = [(0, 0), (size - 1, 0), (size - 1, size - 1), (0, size - 1)]
    H = compute_homography(corners, size)
    # H debería ser (proporcional a) la identidad 3x3
    H_norm = H / H[2, 2]
    expected = np.eye(3)
    np.testing.assert_allclose(H_norm, expected, atol=1e-6)


def test_warp_board_output_shape() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    corners = [(0, 0), (639, 0), (639, 479), (0, 479)]
    H = compute_homography(corners, 320)
    out = warp_board(img, H, 320)
    assert out.shape == (320, 320, 3)


# ---------- CornerSelector ----------

def test_corner_selector_collects_up_to_four_clicks() -> None:
    sel = CornerSelector("test")
    EVT = 1  # cv2.EVENT_LBUTTONDOWN
    for x, y in [(10, 10), (20, 20), (30, 30), (40, 40), (50, 50)]:
        sel.on_mouse(EVT, x, y, 0, None)
    # Solo guarda los primeros 4
    assert sel.points == [(10, 10), (20, 20), (30, 30), (40, 40)]


def test_corner_selector_ignores_non_click_events() -> None:
    sel = CornerSelector("test")
    sel.on_mouse(0, 10, 10, 0, None)  # EVENT_MOUSEMOVE
    sel.on_mouse(2, 20, 20, 0, None)  # EVENT_RBUTTONDOWN
    assert sel.points == []


def test_corner_selector_reset() -> None:
    sel = CornerSelector("test")
    EVT = 1
    sel.on_mouse(EVT, 10, 10, 0, None)
    sel.on_mouse(EVT, 20, 20, 0, None)
    assert len(sel.points) == 2
    sel.reset()
    assert sel.points == []


def test_corner_selector_points_returns_copy() -> None:
    """Mutar la lista devuelta no debe afectar al estado interno."""
    sel = CornerSelector("test")
    sel.on_mouse(1, 10, 10, 0, None)
    pts = sel.points
    pts.append((999, 999))
    assert sel.points == [(10, 10)]


def test_corner_selector_set_points_replaces_state() -> None:
    sel = CornerSelector("test")
    sel.on_mouse(1, 10, 10, 0, None)
    sel.set_points([(0, 0), (100, 0), (100, 100), (0, 100)])
    assert sel.points == [(0, 0), (100, 0), (100, 100), (0, 100)]


# ---------- order_corners_tl_tr_br_bl ----------

def test_order_corners_already_sorted() -> None:
    pts = [(10, 10), (100, 10), (100, 100), (10, 100)]  # TL, TR, BR, BL
    assert order_corners_tl_tr_br_bl(pts) == pts


@pytest.mark.parametrize("perm", [
    [(100, 100), (10, 10), (10, 100), (100, 10)],   # BR, TL, BL, TR
    [(10, 100), (100, 10), (10, 10), (100, 100)],   # BL, TR, TL, BR
    [(100, 10), (10, 100), (100, 100), (10, 10)],   # TR, BL, BR, TL
])
def test_order_corners_handles_permutations(perm) -> None:
    expected = [(10, 10), (100, 10), (100, 100), (10, 100)]
    assert order_corners_tl_tr_br_bl(perm) == expected


def test_order_corners_wrong_count_raises() -> None:
    with pytest.raises(ValueError):
        order_corners_tl_tr_br_bl([(0, 0), (1, 0), (1, 1)])


def test_order_corners_with_perspective_distortion() -> None:
    """Cuadrilátero no perfectamente rectangular (vista cenital ligeramente inclinada)."""
    pts = [(50, 30), (250, 50), (240, 220), (60, 200)]  # TL, TR, BR, BL aprox
    ordered = order_corners_tl_tr_br_bl(pts)
    assert ordered[0] == (50, 30)    # TL: min suma
    assert ordered[2] == (240, 220)  # BR: max suma
    assert ordered[1] == (250, 50)   # TR: min y-x
    assert ordered[3] == (60, 200)   # BL: max y-x


# ---------- try_detect_corners ----------

def _make_board_frame(size: int = 480, board_size: int = 320, offset: int = 80) -> np.ndarray:
    """Frame negro con un cuadrado blanco centrado (simula el tablero sobre la mesa)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    x1, y1 = offset, offset
    x2, y2 = offset + board_size, offset + board_size
    img[y1:y2, x1:x2] = 255
    return img


def test_try_detect_corners_finds_white_square() -> None:
    img = _make_board_frame(size=480, board_size=320, offset=80)
    corners = try_detect_corners(img)
    assert corners is not None
    expected = [(80, 80), (399, 80), (399, 399), (80, 399)]
    # Tolerancia de pocos píxeles por el dilate/blur del pipeline
    for got, exp in zip(corners, expected):
        assert abs(got[0] - exp[0]) <= 4
        assert abs(got[1] - exp[1]) <= 4


def test_try_detect_corners_returns_none_on_blank_image() -> None:
    img = np.zeros((480, 480, 3), dtype=np.uint8)
    assert try_detect_corners(img) is None


def test_try_detect_corners_returns_none_when_shape_too_small() -> None:
    """Cuadrado pequeño que no llega al min_area_fraction por defecto."""
    img = np.zeros((480, 480, 3), dtype=np.uint8)
    img[10:60, 10:60] = 255  # Cuadrado de 50x50 (~1% del frame)
    assert try_detect_corners(img) is None


def test_try_detect_corners_rejects_non_square_shape() -> None:
    """Rectángulo muy alargado debe rechazarse por aspect ratio."""
    img = np.zeros((480, 480, 3), dtype=np.uint8)
    img[100:180, 50:430] = 255  # Rectángulo 380x80 (aspect ~4.75)
    assert try_detect_corners(img) is None


def test_try_detect_corners_handles_empty_image() -> None:
    assert try_detect_corners(np.array([])) is None
