"""Estabilizador temporal del estado del tablero.

Mantiene un buffer deslizante de los últimos N estados detectados y aplica
votación por mayoría en cada casilla para filtrar las detecciones ruidosas
provocadas por oclusiones de manos o parpadeos del modelo entre frames.
Solo declara la posición como estable cuando el FEN votado no cambia
durante un tiempo mínimo configurable.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict, deque
from math import ceil
from typing import Deque, Dict, Optional, Tuple

from chess_vision.chess.fen import board_state_to_fen_placement
from chess_vision.types import PieceCode, SquareName


class BoardStateStabilizer:
    """Buffer deslizante con votación por mayoría para estabilizar el estado del tablero."""

    def __init__(self, buffer_size: int, vote_threshold: float, stable_seconds: float) -> None:
        self.buffer_size = buffer_size
        self.vote_threshold = vote_threshold
        self.stable_seconds = stable_seconds
        self._buffer: Deque[Dict[SquareName, PieceCode]] = deque(maxlen=buffer_size)
        self._last_voted_fen: Optional[str] = None
        self._last_change_t: float = time.monotonic()

    def push(self, state: Dict[SquareName, PieceCode]) -> None:
        self._buffer.append(state)

    def voted_state(self) -> Dict[SquareName, PieceCode]:
        if not self._buffer:
            return {}
        n = len(self._buffer)
        needed = ceil(n * self.vote_threshold)

        counts: Dict[SquareName, Counter] = defaultdict(Counter)
        for st in self._buffer:
            for sq, piece in st.items():
                counts[sq][piece] += 1

        voted: Dict[SquareName, PieceCode] = {}
        for sq, c in counts.items():
            winner, count = c.most_common(1)[0]
            empty_count = n - sum(c.values())
            if empty_count >= count:
                continue
            if count >= needed:
                voted[sq] = winner
        return voted

    def update_stability(self) -> Tuple[str, bool, float]:
        """Devuelve (fen_placement_votado, es_estable, segundos_estable)."""
        placement = board_state_to_fen_placement(self.voted_state())
        now = time.monotonic()
        if self._last_voted_fen != placement:
            self._last_voted_fen = placement
            self._last_change_t = now
        stable_for = now - self._last_change_t
        return placement, stable_for >= self.stable_seconds, stable_for
