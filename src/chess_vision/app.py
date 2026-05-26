"""Entrada cv2 clásica: bucle con dos ventanas y atajos de teclado.

Toda la lógica del pipeline vive en `chess_vision.pipeline.Pipeline`.
Este módulo solo se ocupa de:
  - configurar logging,
  - registrar el callback de ratón para las esquinas,
  - mostrar las dos ventanas con `cv2.imshow`,
  - traducir teclas a comandos del pipeline.
"""

from __future__ import annotations

import cv2

from chess_vision.config import load_config
from chess_vision.logging_setup import setup_logging
from chess_vision.pipeline import Pipeline


def _on_mouse_factory(pipeline: Pipeline):
    def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:  # noqa: ARG001
        if event == cv2.EVENT_LBUTTONDOWN:
            pipeline.add_corner_click(x, y)

    return _on_mouse


def main() -> None:
    config = load_config()
    logger = setup_logging(config.log_level, config.log_file)
    logger.info("Chess Vision starting (cv2 mode)")
    logger.info("Auto-detect corners: %s", config.auto_detect_corners)

    pipeline = Pipeline(config, logger)

    cv2.namedWindow("original", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("original", _on_mouse_factory(pipeline))

    try:
        while True:
            result = pipeline.step()

            cv2.imshow("original", result.frame_disp)
            cv2.imshow("rectified", result.board_view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                pipeline.reset()
            if key == ord("a"):
                pipeline.redetect_corners()
            if key == ord("b"):
                pipeline.toggle_bboxes()
            if key == ord("t"):
                pipeline.toggle_turn()
            if key == ord("n"):
                pipeline.rebase()
            if key == ord("s"):
                path = pipeline.save_pgn()
                if path is not None:
                    logger.info("PGN saved to %s", path)

    finally:
        pipeline.close()
        cv2.destroyAllWindows()
