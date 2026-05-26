"""Pipeline de visión y ajedrez desacoplado de la entrada/salida.

La clase `Pipeline` encapsula todo el estado y la lógica del bucle principal
(cámara, esquinas, homografía, YOLO, estabilizador, tracker, Stockfish).
El método `step()` realiza una iteración completa y devuelve un `FrameResult`
con los frames anotados y el estado actual, sin tocar `cv2.imshow` ni
`cv2.waitKey`. Esto permite consumirlo desde una UI cv2 clásica o desde un
servidor web (FastAPI) que sirva los frames como MJPEG.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chess
import chess.engine
import cv2
import numpy as np

from chess_vision.chess.advisor import StockfishAdvisor
from chess_vision.chess.fen import compose_fen
from chess_vision.chess.game_tracker import GameTracker, default_pgn_path
from chess_vision.chess.stabilizer import BoardStateStabilizer
from chess_vision.config import AppConfig
from chess_vision.ui.hud import draw_bboxes, draw_grid, draw_move_arrow, hud_text
from chess_vision.vision.detector import YoloPieceDetector, detections_to_board_state
from chess_vision.vision.geometry import (
    CornerSelector,
    compute_homography,
    try_detect_corners,
    warp_board,
)


_ENGINE_RESTART_BACKOFF_S = 2.0
_STATUS_FLAGS = sorted(
    (
        (value, name)
        for name, value in vars(chess).items()
        if name.startswith("STATUS_")
        and name != "STATUS_VALID"
        and isinstance(value, int)
    ),
    key=lambda item: item[0],
)


def _format_board_status(status: int) -> str:
    if status == chess.STATUS_VALID:
        return "VALID"
    names = [name for value, name in _STATUS_FLAGS if status & value]
    if not names:
        return f"UNKNOWN({status})"
    return "|".join(names)


@dataclass(slots=True)
class FrameResult:
    """Resultado de una iteración del pipeline: frames listos + estado serializable."""

    frame_disp: np.ndarray
    board_view: np.ndarray
    status: str
    fen: str
    last_move: str
    suggestion: str
    eval: Optional[float]
    is_stable: bool
    in_sync: bool
    side_to_move: str
    moves: int
    show_bboxes: bool
    corners_locked: bool
    castling_rights: dict
    en_passant_allowed: bool


class Pipeline:
    """Encapsula el bucle de visión + ajedrez con estado mutable e idempotente.

    Uso:
        pipeline = Pipeline(config, logger)
        while True:
            result = pipeline.step()
            ...  # render result.frame_disp / result.board_view
        pipeline.close()
    """

    def __init__(self, config: AppConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger

        self.cap = cv2.VideoCapture(config.camera_id)
        if not self.cap.isOpened():
            logger.error("Could not open camera id=%s", config.camera_id)
            raise RuntimeError(f"Could not open camera id={config.camera_id}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)

        self.selector = CornerSelector("original")
        self.detector: Optional[YoloPieceDetector] = None
        self.stabilizer = self._new_stabilizer()
        self.advisor: Optional[StockfishAdvisor] = None
        self.tracker = GameTracker()

        self.show_bboxes: bool = False
        self.H: Optional[np.ndarray] = None

        self._last_in_sync: bool = self.tracker.in_sync
        self._last_analysis_fen: Optional[str] = None
        self._last_best_move: str = ""
        self._last_eval: Optional[float] = None
        self._last_analysis_t: float = 0.0
        self._engine_retry_at: float = 0.0
        self._last_inferred_gray: Optional[np.ndarray] = None
        self._last_applied_move: str = ""
        self._last_bbox_dets: List = []
        self._last_voted_placement: str = "8/8/8/8/8/8/8/8"
        self._last_is_stable: bool = False
        self._auto_detect_attempted: bool = False
        self._status: str = self._initial_status()

    def _new_stabilizer(self) -> BoardStateStabilizer:
        return BoardStateStabilizer(
            buffer_size=self.config.buffer_size,
            vote_threshold=self.config.vote_threshold,
            stable_seconds=self.config.stable_seconds,
        )

    def _initial_status(self) -> str:
        return (
            "Auto-detecting corners..."
            if self.config.auto_detect_corners
            else "Click 4 corners: TL, TR, BR, BL"
        )

    def add_corner_click(self, x: int, y: int) -> None:
        """Registra un click manual de esquina (acepta hasta 4)."""
        self.selector.on_mouse(cv2.EVENT_LBUTTONDOWN, int(x), int(y), 0, None)

    def reset(self) -> None:
        self.logger.info("Resetting corners and tracker")
        self.selector.reset()
        self.H = None
        self.stabilizer = self._new_stabilizer()
        self.tracker = GameTracker()
        self._last_in_sync = self.tracker.in_sync
        self._last_analysis_fen = None
        self._last_best_move = ""
        self._last_eval = None
        self._last_analysis_t = 0.0
        self._last_inferred_gray = None
        self._last_applied_move = ""
        self._last_bbox_dets = []
        self._auto_detect_attempted = False
        self._status = self._initial_status()

    def redetect_corners(self) -> None:
        """Re-detecta esquinas conservando el estado de la partida."""
        self.logger.info("Re-detecting corners")
        self.selector.reset()
        self.H = None
        self.stabilizer = self._new_stabilizer()
        self._last_analysis_fen = None
        self._last_best_move = ""
        self._last_eval = None
        self._last_analysis_t = 0.0
        self._last_inferred_gray = None
        self._last_bbox_dets = []
        self._auto_detect_attempted = False
        self._status = "Re-detecting corners..."

    def toggle_bboxes(self) -> None:
        self.show_bboxes = not self.show_bboxes
        self.logger.info("Show bboxes: %s", self.show_bboxes)

    def toggle_turn(self) -> None:
        self.tracker.toggle_turn()
        self.logger.info("Turn toggled; now %s to move", self.tracker.side_to_move())
        self._last_analysis_fen = None  # forzar reanálisis

    def rebase(self) -> bool:
        """Rebase del tracker a la posición estable actual.

        Devuelve True si se aplicó (la posición estaba estable),
        False si no había una posición estable disponible.
        """
        if not self._last_is_stable:
            return False
        self.tracker.rebase_to(
            self._last_voted_placement,
            side_to_move=self.tracker.side_to_move(),
        )
        self._last_applied_move = ""
        self._last_analysis_fen = None
        self.logger.info(
            "Tracker rebased; side to move: %s", self.tracker.side_to_move()
        )
        return True

    def apply_settings(self, payload: dict) -> None:
        """Aplica ajustes parciales en caliente.

        Claves aceptadas:
          - allow_castling: bool        → activa/desactiva los 4 enroques.
          - allow_en_passant: bool      → activa/desactiva capturas al paso.
          - castling_rights: {K,Q,k,q}  → control granular por bando/lado.
        """
        if "allow_en_passant" in payload:
            self.tracker.set_en_passant_allowed(bool(payload["allow_en_passant"]))
            self._last_analysis_fen = None  # forzar reanálisis con la nueva regla

        if "allow_castling" in payload:
            v = bool(payload["allow_castling"])
            self.tracker.set_castling_rights(v, v, v, v)
            self._last_analysis_fen = None

        cr = payload.get("castling_rights")
        if isinstance(cr, dict):
            self.tracker.set_castling_rights(
                bool(cr.get("K", False)),
                bool(cr.get("Q", False)),
                bool(cr.get("k", False)),
                bool(cr.get("q", False)),
            )
            self._last_analysis_fen = None

        self.logger.info("Settings applied: %s", payload)

    def save_pgn(self) -> Optional[Path]:
        """Guarda la partida en PGN si hay al menos una jugada. Devuelve la ruta o None."""
        if not self.tracker.move_history_uci():
            return None
        path = default_pgn_path()
        self.tracker.save_pgn(path)
        self._status = f"Saved PGN -> {path}"
        self.logger.info("PGN saved to %s", path)
        return path

    def close(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass
        if self.advisor is not None:
            self.advisor.close()
        if self.tracker.move_history_uci():
            path = default_pgn_path()
            self.tracker.save_pgn(path)
            self.logger.info("PGN saved to %s", path)

    def step(self) -> FrameResult:
        """Ejecuta una iteración del pipeline y devuelve los frames + estado."""
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return self._camera_failure_result()

        frame_disp = frame.copy()
        for i, (x, y) in enumerate(self.selector.points):
            cv2.circle(frame_disp, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(
                frame_disp,
                str(i + 1),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        board_view = np.zeros(
            (self.config.board_size_px, self.config.board_size_px, 3),
            dtype=np.uint8,
        )
        voted_placement = "8/8/8/8/8/8/8/8"
        is_stable = False
        stable_for = 0.0
        current_fen = ""

        if (
            self.H is None
            and self.config.auto_detect_corners
            and len(self.selector.points) < 4
        ):
            detected = try_detect_corners(frame)
            if detected is not None:
                self.selector.set_points(detected)
            elif not self._auto_detect_attempted:
                self._status = "Auto-detect failed: click 4 corners (TL, TR, BR, BL)"
                self.logger.warning(
                    "Auto-detect failed; manual corner selection required"
                )
            self._auto_detect_attempted = True

        if len(self.selector.points) == 4 and self.H is None:
            self.H = compute_homography(self.selector.points, self.config.board_size_px)
            self._status = "Board locked. Stabilizing..."
            self.logger.info("Board locked; homography computed")
            if self.detector is None:
                self.detector = YoloPieceDetector(self.config)
            if self.advisor is None:
                self.advisor = StockfishAdvisor(self.config.stockfish_path)

        if self.H is not None and self.detector is not None:
            board_view = warp_board(frame, self.H, self.config.board_size_px)
            gray = cv2.cvtColor(board_view, cv2.COLOR_BGR2GRAY)

            if self._last_inferred_gray is None:
                motion = float("inf")
            else:
                motion = float(cv2.absdiff(gray, self._last_inferred_gray).mean())

            if motion > self.config.motion_threshold:
                dets, bbox_dets = self.detector.infer_with_boxes(frame, self.H)
                state = detections_to_board_state(
                    dets,
                    enforce_kings=self.config.enforce_kings,
                    king_candidate_pieces=self.config.king_candidate_pieces,
                )
                self.stabilizer.push(state)
                self._last_inferred_gray = gray
                self._last_bbox_dets = bbox_dets

            voted_placement, is_stable, stable_for = self.stabilizer.update_stability()

            if is_stable:
                applied = self.tracker.try_apply_position(voted_placement)
                if applied is not None:
                    self._last_applied_move = applied.uci()
                    self.logger.info("Applied move: %s", self._last_applied_move)
                if self.tracker.in_sync != self._last_in_sync:
                    if self.tracker.in_sync:
                        self.logger.info("Tracker back in sync")
                    else:
                        self.logger.warning(
                            "Tracker out of sync; press 'n' to rebase"
                        )
                    self._last_in_sync = self.tracker.in_sync

            current_fen = (
                self.tracker.current_fen()
                if self.tracker.in_sync
                else compose_fen(voted_placement)
            )

            if motion <= self.config.motion_threshold:
                self._status = f"Idle ({stable_for:.1f}s, no motion)"
            elif is_stable and not self.tracker.in_sync:
                self._status = "OUT OF SYNC (press 'n' to rebase)"
            elif is_stable:
                self._status = (
                    f"Board stable ({stable_for:.1f}s) — "
                    f"{self.tracker.side_to_move()} to move"
                )
            else:
                self._status = "Stabilizing..."

            draw_grid(board_view)

            if self.advisor is not None and is_stable and self.tracker.in_sync:
                self._maybe_analyze(current_fen)

        self._last_voted_placement = voted_placement
        self._last_is_stable = is_stable

        suggestion = ""
        if is_stable and self.tracker.in_sync and self._last_best_move:
            ev = (
                f"{self._last_eval:+.2f}"
                if self._last_eval is not None
                else "?"
            )
            suggestion = f"{self._last_best_move} ({ev})"

        hud_lines = [
            f"Status: {self._status}",
            f"Moves: {len(self.tracker.move_history_uci())} | Last: {self._last_applied_move or '-'}",
        ]
        if current_fen:
            hud_lines.append(f"FEN: {current_fen}")
        hud_lines.append(f"Suggestion: {suggestion or '(waiting)'}")

        if (
            is_stable
            and self.tracker.in_sync
            and self._last_best_move
            and self._last_best_move != "(none)"
        ):
            draw_move_arrow(board_view, self._last_best_move)

        if self.show_bboxes:
            draw_bboxes(frame_disp, self._last_bbox_dets)

        hud_text(frame_disp, hud_lines[:4])
        hud_text(board_view, hud_lines[0:2] + hud_lines[3:4])

        suggestion_uci = (
            self._last_best_move
            if self._last_best_move and self._last_best_move != "(none)"
            else ""
        )

        return FrameResult(
            frame_disp=frame_disp,
            board_view=board_view,
            status=self._status,
            fen=current_fen,
            last_move=self._last_applied_move,
            suggestion=suggestion_uci,
            eval=(
                self._last_eval
                if (is_stable and self.tracker.in_sync)
                else None
            ),
            is_stable=is_stable,
            in_sync=self.tracker.in_sync,
            side_to_move=self.tracker.side_to_move(),
            moves=len(self.tracker.move_history_uci()),
            show_bboxes=self.show_bboxes,
            corners_locked=self.H is not None,
            castling_rights=self.tracker.castling_rights_dict(),
            en_passant_allowed=self.tracker.en_passant_allowed(),
        )

    def _camera_failure_result(self) -> FrameResult:
        self._status = "Camera read failed"
        time.sleep(0.05)
        h = self.config.camera_height or 720
        w = self.config.camera_width or 1280
        blank_orig = np.zeros((h, w, 3), dtype=np.uint8)
        blank_board = np.zeros(
            (self.config.board_size_px, self.config.board_size_px, 3),
            dtype=np.uint8,
        )
        hud_text(blank_orig, [f"Status: {self._status}"])
        hud_text(blank_board, [f"Status: {self._status}"])
        return FrameResult(
            frame_disp=blank_orig,
            board_view=blank_board,
            status=self._status,
            fen="",
            last_move=self._last_applied_move,
            suggestion="",
            eval=None,
            is_stable=False,
            in_sync=self.tracker.in_sync,
            side_to_move=self.tracker.side_to_move(),
            moves=len(self.tracker.move_history_uci()),
            show_bboxes=self.show_bboxes,
            corners_locked=self.H is not None,
            castling_rights=self.tracker.castling_rights_dict(),
            en_passant_allowed=self.tracker.en_passant_allowed(),
        )

    def _maybe_analyze(self, current_fen: str) -> None:
        now = time.monotonic()
        if now < self._engine_retry_at:
            return
        if not (
            current_fen != self._last_analysis_fen
            or (now - self._last_analysis_t) > self.config.advisor_cooldown_s
        ):
            return
        try:
            board = chess.Board(current_fen)
            status_flags = board.status()
            if status_flags != chess.STATUS_VALID:
                self.logger.warning(
                    "Skipping analysis; invalid position: %s (status=%s) FEN=%s",
                    _format_board_status(status_flags),
                    status_flags,
                    current_fen,
                )
                self._last_best_move = ""
                self._last_eval = None
                self._last_analysis_fen = current_fen
                self._last_analysis_t = now
                return
            self._last_best_move, self._last_eval = self.advisor.analyze(
                current_fen, self.config.stockfish_time_limit_s
            )
            self._last_analysis_fen = current_fen
            self._last_analysis_t = now
        except chess.engine.EngineTerminatedError:
            self.logger.exception("Stockfish engine terminated; restarting")
            try:
                self.advisor.restart()
                self.logger.info("Stockfish engine restarted")
                self._engine_retry_at = 0.0
            except Exception:
                self.logger.exception("Stockfish restart failed")
                self._engine_retry_at = now + _ENGINE_RESTART_BACKOFF_S
            self._last_best_move = ""
            self._last_eval = None
            self._last_analysis_fen = None
            self._last_analysis_t = now
        except Exception:
            self.logger.exception(
                "Stockfish analysis failed for FEN: %s", current_fen
            )
            self._last_best_move = ""
            self._last_eval = None
            self._last_analysis_fen = None
            self._last_analysis_t = now
