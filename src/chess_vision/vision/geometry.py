"""Geometría de visión para la rectificación del tablero.

Gestiona la selección de las 4 esquinas del tablero (manual por clicks o automática
mediante heurísticas de visión clásica), calcula la homografía de perspectiva y
transforma cada frame de cámara a una vista cenital cuadrada. También convierte
coordenadas de píxel a nombres de casilla.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from chess_vision.types import SquareName


class CornerSelector:
    """Captura las 4 esquinas del tablero mediante clicks del ratón.

    Orden esperado: superior-izquierda, superior-derecha,
    inferior-derecha, inferior-izquierda.
    """

    def __init__(self, window_name: str) -> None:
        self.window_name = window_name
        self._points: List[Tuple[int, int]] = []

    @property
    def points(self) -> List[Tuple[int, int]]:
        return list(self._points)

    def reset(self) -> None:
        self._points.clear()

    def set_points(self, pts: Sequence[Tuple[int, int]]) -> None:
        """Reemplaza las esquinas (usado por la auto-detección)."""
        self._points = [(int(x), int(y)) for x, y in pts]

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:  # noqa: ARG002
        if event == cv2.EVENT_LBUTTONDOWN and len(self._points) < 4:
            self._points.append((x, y))


def compute_homography(corners_xy: Sequence[Tuple[int, int]], dst_size: int) -> np.ndarray:
    """Calcula la homografía de perspectiva desde las 4 esquinas a un destino cuadrado."""
    if len(corners_xy) != 4:
        raise ValueError("Need exactly 4 corners")
    src = np.array(corners_xy, dtype=np.float32)
    dst = np.array(
        [(0, 0), (dst_size - 1, 0), (dst_size - 1, dst_size - 1), (0, dst_size - 1)],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst)


def warp_board(frame_bgr: np.ndarray, H: np.ndarray, dst_size: int) -> np.ndarray:
    """Aplica la homografía para obtener la vista cenital del tablero."""
    return cv2.warpPerspective(frame_bgr, H, (dst_size, dst_size))


def square_from_xy(x: float, y: float, board_size: int) -> Optional[SquareName]:
    """Convierte coordenadas (x, y) en la imagen rectificada al nombre de casilla.

    Asume orientación estándar: a8 en esquina superior-izquierda, a1 en inferior-izquierda.
    Devuelve None si el punto está fuera del tablero.
    """
    if not (0 <= x < board_size and 0 <= y < board_size):
        return None
    cell = board_size / 8.0
    file_i = int(x // cell)        # 0..7  →  a..h
    rank_from_top = int(y // cell)  # 0..7  →  fila 8..1
    rank = 8 - rank_from_top
    return f"{chr(ord('a') + file_i)}{rank}"


# ---------- Auto-detección de esquinas (heurística clásica) ----------

def order_corners_tl_tr_br_bl(
    pts: Sequence[Tuple[float, float]],
) -> List[Tuple[int, int]]:
    """Ordena 4 puntos como TL, TR, BR, BL para que coincida con el flujo manual.

    Usa el truco clásico: TL = min(x+y), BR = max(x+y),
    TR = min(y-x), BL = max(y-x).
    """
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if arr.shape[0] != 4:
        raise ValueError("order_corners_tl_tr_br_bl requires exactly 4 points")
    s = arr.sum(axis=1)
    diff = arr[:, 1] - arr[:, 0]
    tl = arr[int(np.argmin(s))]
    br = arr[int(np.argmax(s))]
    tr = arr[int(np.argmin(diff))]
    bl = arr[int(np.argmax(diff))]
    ordered = [tl, tr, br, bl]
    return [(int(round(p[0])), int(round(p[1]))) for p in ordered]


def _validate_quadrilateral(
    pts_ordered: Sequence[Tuple[int, int]],
    aspect_min: float = 0.7,
    aspect_max: float = 1.4,
    side_ratio_min: float = 0.7,
) -> bool:
    """Comprueba que el cuadrilátero detectado se parece a un tablero cuadrado."""
    arr = np.asarray(pts_ordered, dtype=np.float32)
    x_min, y_min = arr.min(axis=0)
    x_max, y_max = arr.max(axis=0)
    bbox_w = x_max - x_min
    bbox_h = y_max - y_min
    if bbox_w <= 1 or bbox_h <= 1:
        return False
    aspect = bbox_w / bbox_h
    if not (aspect_min <= aspect <= aspect_max):
        return False
    sides = [
        float(np.linalg.norm(arr[(i + 1) % 4] - arr[i]))
        for i in range(4)
    ]
    if max(sides) == 0 or min(sides) / max(sides) < side_ratio_min:
        return False
    return True


def try_detect_corners(
    frame_bgr: np.ndarray,
    min_area_fraction: float = 0.15,
) -> Optional[List[Tuple[int, int]]]:
    """Intenta detectar las 4 esquinas del tablero usando contornos.

    Devuelve los 4 puntos ordenados como TL, TR, BR, BL si encuentra un
    cuadrilátero candidato válido; None si no.

    Pipeline: gris → blur → Canny → dilate → contornos externos → mayor área
    aproximada a 4 vértices → validación geométrica.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    min_area = h * w * min_area_fraction

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            break
        peri = cv2.arcLength(cnt, True)
        for eps_factor in (0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.12):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                ordered = order_corners_tl_tr_br_bl(approx.reshape(4, 2))
                if _validate_quadrilateral(ordered):
                    return ordered
    return None
