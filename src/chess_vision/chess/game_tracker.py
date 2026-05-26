"""Tracking de partida: deduce movimientos a partir de posiciones detectadas.

Mantiene un `chess.Board` interno que representa la verdad autoritativa de la
partida. Cuando recibe una nueva posición estable detectada por la cámara,
busca un único movimiento legal que la produzca y, si lo encuentra, lo aplica.

Esto permite:
  - Mantener correctamente el turno (alternancia automática),
  - Conservar derechos de enroque y en-passant,
  - Exportar la partida completa a formato PGN al terminar.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import List, Optional

import chess
import chess.pgn


class GameTracker:
    """Reconstruye la secuencia de jugadas a partir de placements detectados."""

    def __init__(self, starting_fen: Optional[str] = None) -> None:
        self.board = chess.Board(starting_fen) if starting_fen else chess.Board()
        self.in_sync: bool = True  # True si el último placement detectado coincidió con el tracker
        self._allow_en_passant: bool = True

    def current_fen(self) -> str:
        return self.board.fen()

    def current_placement(self) -> str:
        return self.board.board_fen()

    def side_to_move(self) -> str:
        return "w" if self.board.turn == chess.WHITE else "b"

    def move_history_uci(self) -> List[str]:
        return [m.uci() for m in self.board.move_stack]

    def castling_rights_dict(self) -> dict:
        """Devuelve los derechos de enroque actuales como dict con claves K/Q/k/q."""
        cr = self.board.castling_rights
        return {
            "K": bool(cr & chess.BB_H1),
            "Q": bool(cr & chess.BB_A1),
            "k": bool(cr & chess.BB_H8),
            "q": bool(cr & chess.BB_A8),
        }

    def en_passant_allowed(self) -> bool:
        return self._allow_en_passant

    def try_apply_position(self, detected_placement: str) -> Optional[chess.Move]:
        """Intenta avanzar el tablero interno hasta `detected_placement`.

        Devuelve el `chess.Move` aplicado si encuentra una jugada legal única
        que produzca esa posición. Si la posición ya coincide, devuelve None
        y mantiene `in_sync = True`. Si no se encuentra (o hay ambigüedad),
        marca `in_sync = False` y devuelve None.

        Si `_allow_en_passant` es False, las capturas al paso se descartan
        como candidatas (los enroques se controlan vía `board.castling_rights`,
        que `python-chess` ya respeta al generar `legal_moves`).
        """
        if self.board.board_fen() == detected_placement:
            self.in_sync = True
            return None

        candidates: List[chess.Move] = []
        for move in list(self.board.legal_moves):
            if not self._allow_en_passant and self.board.is_en_passant(move):
                continue
            self.board.push(move)
            matches = self.board.board_fen() == detected_placement
            self.board.pop()
            if matches:
                candidates.append(move)

        if len(candidates) == 1:
            move = candidates[0]
            self.board.push(move)
            if not self._allow_en_passant:
                self.board.ep_square = None
            self.in_sync = True
            return move

        self.in_sync = False
        return None

    def toggle_turn(self) -> None:
        """Invierte el turno actual del tablero interno.

        Útil si la primera posición estable detectada NO corresponde al turno
        de blancas (p. ej. la app arranca con el oponente listo para mover).
        """
        self.board.turn = not self.board.turn

    def set_castling_rights(
        self,
        white_kingside: bool,
        white_queenside: bool,
        black_kingside: bool,
        black_queenside: bool,
    ) -> None:
        """Sobrescribe los derechos de enroque del board interno."""
        rights = chess.BB_EMPTY
        if white_kingside:
            rights |= chess.BB_H1
        if white_queenside:
            rights |= chess.BB_A1
        if black_kingside:
            rights |= chess.BB_H8
        if black_queenside:
            rights |= chess.BB_A8
        self.board.castling_rights = rights

    def set_en_passant_allowed(self, allowed: bool) -> None:
        """Permite o bloquea las capturas al paso a partir de este momento."""
        self._allow_en_passant = bool(allowed)
        if not allowed:
            self.board.ep_square = None

    def rebase_to(self, placement: str, side_to_move: str = "w") -> None:
        """Reinicia el tracker usando `placement` como nueva posición de partida.

        Borra el historial: la partida exportada empezará desde aquí.
        """
        fen = f"{placement} {side_to_move} - - 0 1"
        self.board = chess.Board(fen)
        self.in_sync = True

    def to_pgn(self) -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = "Chess Vision live capture"
        game.headers["Date"] = _dt.date.today().strftime("%Y.%m.%d")
        node = game
        # Reconstruir desde el principio para mantener el árbol PGN correcto
        replay = chess.Board(self.board.starting_fen) if hasattr(self.board, "starting_fen") else chess.Board()
        for move in self.board.move_stack:
            node = node.add_variation(move)
            replay.push(move)
        return str(game)

    def save_pgn(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_pgn(), encoding="utf-8")


def default_pgn_path(directory: Path = Path("partidas")) -> Path:
    """Genera una ruta única basada en el timestamp actual."""
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return directory / f"partida_{ts}.pgn"
