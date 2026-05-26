"""Elementos de interfaz gráfica sobre las ventanas OpenCV.

Proporciona funciones para dibujar la rejilla 8×8 sobre la vista rectificada
del tablero, renderizar líneas de texto como HUD y dibujar la flecha de la
mejor jugada sugerida por el motor.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np


def draw_grid(img: np.ndarray, color: Tuple[int, int, int] = (80, 80, 80)) -> None:
    """Dibuja la rejilla 8×8 sobre la imagen rectificada del tablero (in-place)."""
    h, w = img.shape[:2]
    step_x, step_y = w // 8, h // 8
    for i in range(1, 8):
        cv2.line(img, (i * step_x, 0), (i * step_x, h), color, 1)
        cv2.line(img, (0, i * step_y), (w, i * step_y), color, 1)


def hud_text(img: np.ndarray, lines: Sequence[str]) -> None:
    """Renderiza una lista de líneas de texto como HUD en la esquina superior izquierda (in-place)."""
    y = 24
    for line in lines:
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        y += 22


def draw_bboxes(
    img: np.ndarray,
    boxes: Iterable[Tuple[float, float, float, float, str, float]],
    color: Tuple[int, int, int] = (0, 255, 255),
) -> None:
    """Dibuja bounding boxes y etiqueta con pieza/confianza (in-place)."""
    for x1, y1, x2, y2, piece, conf in boxes:
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(img, p1, p2, color, 2)
        label = f"{piece} {conf:.2f}"
        text_pos = (p1[0], max(0, p1[1] - 6))
        cv2.putText(img, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def _square_center_px(square: str, board_size: int) -> Optional[Tuple[int, int]]:
    """Devuelve el píxel central de una casilla en la imagen rectificada.

    Asume orientación a8 = top-left, a1 = bottom-left.
    Devuelve None si la casilla es inválida.
    """
    if len(square) != 2:
        return None
    file_c, rank_c = square[0], square[1]
    if not ("a" <= file_c <= "h") or not ("1" <= rank_c <= "8"):
        return None
    file_i = ord(file_c) - ord("a")          # 0..7
    rank_from_top = 8 - int(rank_c)          # 0..7 (rank 8 -> fila 0)
    cell = board_size / 8.0
    cx = int((file_i + 0.5) * cell)
    cy = int((rank_from_top + 0.5) * cell)
    return cx, cy


def draw_move_arrow(
    img: np.ndarray,
    move_uci: str,
    color: Tuple[int, int, int] = (0, 255, 80),
) -> None:
    """Dibuja una flecha desde la casilla origen a la destino de un movimiento UCI (in-place).

    Acepta movimientos UCI estándar (`e2e4`) y promociones (`e7e8q`).
    Silenciosamente no dibuja nada si la cadena no es interpretable.
    """
    if not move_uci or len(move_uci) < 4:
        return
    src_sq, dst_sq = move_uci[0:2], move_uci[2:4]
    h, w = img.shape[:2]
    board_size = min(h, w)
    src = _square_center_px(src_sq, board_size)
    dst = _square_center_px(dst_sq, board_size)
    if src is None or dst is None:
        return
    cv2.arrowedLine(img, src, dst, color, thickness=4, line_type=cv2.LINE_AA, tipLength=0.18)
