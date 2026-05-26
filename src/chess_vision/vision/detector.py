"""Detección de piezas de ajedrez con YOLOv8.

Ejecuta inferencia sobre el frame original, proyecta los centros de los
bounding boxes a la vista rectificada con la homografía y mapea el resultado
a casillas de la cuadrícula 8×8. Resuelve conflictos cuando varias detecciones
caen en la misma casilla. También expone los bounding boxes para depuración.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from ultralytics import YOLO

from chess_vision.config import AppConfig
from chess_vision.types import PieceCode, SquareName
from chess_vision.vision.geometry import square_from_xy


def _project_point(H: np.ndarray, x: float, y: float) -> Optional[Tuple[float, float]]:
    """Proyecta un punto 2D con la homografía H (frame original -> rectificado)."""
    denom = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if denom == 0:
        return None
    px = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / denom
    py = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / denom
    if not np.isfinite(px) or not np.isfinite(py):
        return None
    return float(px), float(py)


class YoloPieceDetector:
    """Wrapper de YOLO: infiere sobre el frame original y mapea a casillas."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.model = YOLO(config.yolo_model_path)

    def infer_with_boxes(
        self, frame_bgr: np.ndarray, H: np.ndarray
    ) -> Tuple[
        List[Tuple[SquareName, PieceCode, float]],
        List[Tuple[float, float, float, float, PieceCode, float]],
    ]:
        """Devuelve detecciones para tablero y bounding boxes en el frame original."""
        results = self.model.predict(frame_bgr, verbose=False)
        if not results:
            return [], []
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return [], []

        out: List[Tuple[SquareName, PieceCode, float]] = []
        boxes: List[Tuple[float, float, float, float, PieceCode, float]] = []
        for i in range(len(r0.boxes)):
            b = r0.boxes[i]
            cls_id = int(b.cls.item())
            conf = float(b.conf.item())
            if conf < self.config.yolo_conf_threshold:
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            piece = self.config.class_id_to_piece.get(cls_id)
            if piece is None:
                continue
            boxes.append((x1, y1, x2, y2, piece, conf))

            cx = (x1 + x2) / 2.0
            cy = y1 + self.config.bbox_anchor_y * (y2 - y1)
            projected = _project_point(H, cx, cy)
            if projected is None:
                continue
            px, py = projected
            sq = square_from_xy(px, py, self.config.board_size_px)
            if sq is None:
                continue
            out.append((sq, piece, conf))
        return out, boxes


def _enforce_single_king(
    best: Dict[SquareName, Tuple[PieceCode, float]],
    color: str,
    candidate_pieces: Sequence[str] = ("Q",),
) -> None:
    """Fuerza exactamente un rey del color dado, in-place.

    Aprovecha que en ajedrez solo puede haber un rey por bando. Como el
    modelo confunde el rey con otras piezas (reina y, en negras, también el
    alfil), se corrige así:
      - Si hay >1 rey, se conserva el de mayor confianza y los demás pasan
        a reina.
      - Si hay 0 reyes, se promueve a rey la pieza de mayor confianza cuyo
        tipo esté en `candidate_pieces` (p. ej. reina o alfil).
      - Si no hay ningún candidato, no se puede inventar un rey (la casilla
        simplemente no se detectó); se deja como está.

    AVISO: la pieza que se promueve a rey es la de mayor confianza entre las
    candidatas, que NO tiene por qué ser el rey real. La posición quedará
    válida para Stockfish, pero el rey puede acabar en una casilla
    equivocada (sobre todo al promover un alfil, que puede estar en
    cualquier sitio). Es un parche para que el motor no falle, no un
    sustituto de reentrenar el modelo.
    """
    king_code = f"{color}K"
    kings = sorted(
        ((sq, conf) for sq, (p, conf) in best.items() if p == king_code),
        key=lambda x: x[1],
        reverse=True,
    )
    if len(kings) == 1:
        return
    if len(kings) > 1:
        queen_code = f"{color}Q"
        for sq, conf in kings[1:]:
            best[sq] = (queen_code, conf)
        return

    candidate_codes = {f"{color}{letter}" for letter in candidate_pieces}
    candidates = sorted(
        ((sq, conf) for sq, (p, conf) in best.items() if p in candidate_codes),
        key=lambda x: x[1],
        reverse=True,
    )
    if candidates:
        sq, conf = candidates[0]
        best[sq] = (king_code, conf)


def detections_to_board_state(
    detections: Iterable[Tuple[SquareName, PieceCode, float]],
    enforce_kings: bool = False,
    king_candidate_pieces: Sequence[str] = ("Q",),
) -> Dict[SquareName, PieceCode]:
    """Colapsa las detecciones a una pieza por casilla, conservando la de mayor confianza.

    Si `enforce_kings` es True, fuerza exactamente un rey por color para
    evitar posiciones inválidas (`STATUS_NO_*_KING`) provocadas por la
    confusión del modelo. `king_candidate_pieces` indica qué tipos de pieza
    se consideran candidatos a rey cuando no se detecta ninguno (p. ej.
    `["Q", "B"]` para recuperar reyes confundidos con reina o alfil).
    """
    best: Dict[SquareName, Tuple[PieceCode, float]] = {}
    for sq, piece, conf in detections:
        prev = best.get(sq)
        if prev is None or conf > prev[1]:
            best[sq] = (piece, conf)
    if enforce_kings:
        _enforce_single_king(best, "w", king_candidate_pieces)
        _enforce_single_king(best, "b", king_candidate_pieces)
    return {sq: piece for sq, (piece, _) in best.items()}
