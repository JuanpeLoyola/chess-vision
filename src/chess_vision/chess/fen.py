"""Conversión del estado del tablero al formato FEN estándar de ajedrez.

Transforma un diccionario {casilla: pieza} en la cadena de colocación FEN
y ensambla el FEN completo con el resto de campos (turno, enroques, etc.).
"""

from __future__ import annotations

from typing import Dict, List

from chess_vision.types import PieceCode, SquareName


def _piece_to_fen_char(piece: PieceCode) -> str:
    """Convierte un código interno de pieza (ej. 'wP', 'bK') a carácter FEN."""
    color, p = piece[0], piece[1]
    char = {"P": "p", "N": "n", "B": "b", "R": "r", "Q": "q", "K": "k"}[p]
    return char.upper() if color == "w" else char


def board_state_to_fen_placement(state: Dict[SquareName, PieceCode]) -> str:
    """Convierte el estado del tablero al campo de colocación del FEN (fila 8 primero)."""
    ranks: List[str] = []
    for rank in range(8, 0, -1):
        empties = 0
        parts: List[str] = []
        for file_i in range(8):
            sq = f"{chr(ord('a') + file_i)}{rank}"
            piece = state.get(sq, ".")
            if piece == ".":
                empties += 1
            else:
                if empties:
                    parts.append(str(empties))
                    empties = 0
                parts.append(_piece_to_fen_char(piece))
        if empties:
            parts.append(str(empties))
        ranks.append("".join(parts))
    return "/".join(ranks)


def compose_fen(
    placement: str,
    side_to_move: str = "w",
    castling: str = "-",
    en_passant: str = "-",
    halfmove_clock: int = 0,
    fullmove_number: int = 1,
) -> str:
    """Ensambla un FEN completo a partir de sus componentes."""
    return f"{placement} {side_to_move} {castling} {en_passant} {halfmove_clock} {fullmove_number}"
