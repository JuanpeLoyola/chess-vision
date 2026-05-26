"""Interfaz con el motor de ajedrez Stockfish.

Conecta con Stockfish mediante el protocolo UCI a través de python-chess,
envía una posición en formato FEN y devuelve la mejor jugada junto con
la evaluación en unidades de peón desde la perspectiva del bando que mueve.
"""

from __future__ import annotations

from typing import Optional, Tuple

import chess
import chess.engine


class StockfishAdvisor:
    """Wrapper UCI de Stockfish para obtener la mejor jugada de una posición FEN."""

    def __init__(self, stockfish_path: str) -> None:
        self.stockfish_path = stockfish_path
        self.engine = self._start_engine()

    def _start_engine(self) -> chess.engine.SimpleEngine:
        return chess.engine.SimpleEngine.popen_uci(self.stockfish_path)

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass

    def restart(self) -> None:
        """Reinicia el proceso del motor si se ha terminado inesperadamente."""
        try:
            self.engine.quit()
        except Exception:
            pass
        self.engine = self._start_engine()

    def analyze(self, fen: str, time_limit_s: float) -> Tuple[str, Optional[float]]:
        """Devuelve (mejor_jugada_uci, evaluación_en_peones) para la posición dada.

        La evaluación es relativa al bando que mueve. El jaque mate se representa
        como ±1000.0. Si no se encuentra jugada devuelve ("(none)", None).
        """
        board = chess.Board(fen)
        info = self.engine.analyse(board, chess.engine.Limit(time=time_limit_s))

        pv = info.get("pv")
        best_move = pv[0].uci() if pv else "(none)"

        eval_pawns: Optional[float] = None
        score = info.get("score")
        if score is not None:
            s = score.pov(board.turn)
            if s.is_mate():
                mate_in = s.mate()
                if mate_in is not None:
                    eval_pawns = 1000.0 if mate_in > 0 else -1000.0
            else:
                cp = s.score(mate_score=100_000)
                if cp is not None:
                    eval_pawns = float(cp) / 100.0

        return best_move, eval_pawns
