"""Tests para chess_vision.chess.fen."""

from __future__ import annotations

import pytest

from chess_vision.chess.fen import (
    _piece_to_fen_char,
    board_state_to_fen_placement,
    compose_fen,
)


# ---------- _piece_to_fen_char ----------

@pytest.mark.parametrize(
    "code,expected",
    [
        ("wP", "P"), ("wN", "N"), ("wB", "B"),
        ("wR", "R"), ("wQ", "Q"), ("wK", "K"),
        ("bP", "p"), ("bN", "n"), ("bB", "b"),
        ("bR", "r"), ("bQ", "q"), ("bK", "k"),
    ],
)
def test_piece_to_fen_char(code: str, expected: str) -> None:
    assert _piece_to_fen_char(code) == expected


# ---------- board_state_to_fen_placement ----------

def test_empty_board() -> None:
    assert board_state_to_fen_placement({}) == "8/8/8/8/8/8/8/8"


def test_initial_position() -> None:
    state = {}
    # White back rank (rank 1)
    for file_i, piece in enumerate(["wR", "wN", "wB", "wQ", "wK", "wB", "wN", "wR"]):
        state[f"{chr(ord('a') + file_i)}1"] = piece
    # White pawns (rank 2)
    for file_i in range(8):
        state[f"{chr(ord('a') + file_i)}2"] = "wP"
    # Black pawns (rank 7)
    for file_i in range(8):
        state[f"{chr(ord('a') + file_i)}7"] = "bP"
    # Black back rank (rank 8)
    for file_i, piece in enumerate(["bR", "bN", "bB", "bQ", "bK", "bB", "bN", "bR"]):
        state[f"{chr(ord('a') + file_i)}8"] = piece

    placement = board_state_to_fen_placement(state)
    assert placement == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_single_piece_in_center() -> None:
    placement = board_state_to_fen_placement({"e4": "wP"})
    assert placement == "8/8/8/8/4P3/8/8/8"


def test_single_piece_corner_a1() -> None:
    placement = board_state_to_fen_placement({"a1": "wK"})
    assert placement == "8/8/8/8/8/8/8/K7"


def test_single_piece_corner_h8() -> None:
    placement = board_state_to_fen_placement({"h8": "bK"})
    assert placement == "7k/8/8/8/8/8/8/8"


def test_two_pieces_same_rank() -> None:
    placement = board_state_to_fen_placement({"a4": "wR", "h4": "bR"})
    assert placement == "8/8/8/8/R6r/8/8/8"


def test_explicit_empty_dot_treated_as_empty() -> None:
    # If the dict has explicit "." entries, they should NOT be rendered as pieces.
    placement = board_state_to_fen_placement({"e4": ".", "d4": "wP"})
    assert placement == "8/8/8/8/3P4/8/8/8"


# ---------- compose_fen ----------

def test_compose_fen_defaults() -> None:
    fen = compose_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
    assert fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"


def test_compose_fen_custom_fields() -> None:
    fen = compose_fen("8/8/8/8/8/8/8/8", side_to_move="b", castling="KQkq",
                      en_passant="e3", halfmove_clock=5, fullmove_number=12)
    assert fen == "8/8/8/8/8/8/8/8 b KQkq e3 5 12"
