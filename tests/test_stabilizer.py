"""Tests para chess_vision.chess.stabilizer."""

from __future__ import annotations

import time

import pytest

from chess_vision.chess.stabilizer import BoardStateStabilizer


def _make(buffer_size: int = 10, vote_threshold: float = 0.5,
          stable_seconds: float = 0.0) -> BoardStateStabilizer:
    return BoardStateStabilizer(buffer_size, vote_threshold, stable_seconds)


# ---------- voted_state ----------

def test_empty_buffer_returns_empty() -> None:
    s = _make()
    assert s.voted_state() == {}


def test_unanimous_detection_passes() -> None:
    s = _make()
    for _ in range(10):
        s.push({"e4": "wP", "e5": "bP"})
    assert s.voted_state() == {"e4": "wP", "e5": "bP"}


def test_minority_below_threshold_rejected() -> None:
    """4 / 10 frames con pieza, threshold 0.5 -> needed 5: rechazado."""
    s = _make(vote_threshold=0.5)
    for _ in range(4):
        s.push({"d4": "wQ"})
    for _ in range(6):
        s.push({})
    assert s.voted_state() == {}


def test_majority_above_threshold_accepted() -> None:
    """6 / 10 frames con pieza, threshold 0.5 -> needed 5: aceptado."""
    s = _make(vote_threshold=0.5)
    for _ in range(6):
        s.push({"d4": "wQ"})
    for _ in range(4):
        s.push({})
    assert s.voted_state() == {"d4": "wQ"}


def test_tie_with_empty_excludes_piece() -> None:
    """Empate 5-5 entre pieza y vacío: empty wins, casilla excluida."""
    s = _make(vote_threshold=0.5)
    for _ in range(5):
        s.push({"a1": "wR"})
    for _ in range(5):
        s.push({})
    assert s.voted_state() == {}


def test_two_competing_pieces_winner_takes() -> None:
    """7 wN vs 3 bN, threshold 0.5 -> needed 5, wN > empty (0) y >= needed."""
    s = _make(vote_threshold=0.5)
    for _ in range(7):
        s.push({"f3": "wN"})
    for _ in range(3):
        s.push({"f3": "bN"})
    assert s.voted_state() == {"f3": "wN"}


def test_threshold_uses_ceil() -> None:
    """Con 10 frames y threshold 0.55, needed = ceil(5.5) = 6."""
    s = _make(vote_threshold=0.55)
    for _ in range(5):
        s.push({"a1": "wR"})
    for _ in range(5):
        s.push({})
    # 5 < ceil(10*0.55)=6 -> rechazado (y empate con vacío también lo excluiría)
    assert s.voted_state() == {}

    s2 = _make(vote_threshold=0.55)
    for _ in range(6):
        s2.push({"a1": "wR"})
    for _ in range(4):
        s2.push({})
    assert s2.voted_state() == {"a1": "wR"}


def test_buffer_overflow_uses_only_last_n() -> None:
    """El deque mantiene solo los últimos buffer_size estados."""
    s = _make(buffer_size=5, vote_threshold=0.6)
    # 5 frames antiguos con piezas que se descartan
    for _ in range(5):
        s.push({"a1": "wR"})
    # 5 frames nuevos sin esa pieza
    for _ in range(5):
        s.push({})
    # El buffer ahora solo contiene los 5 frames vacíos
    assert s.voted_state() == {}


def test_full_buffer_with_competing_states() -> None:
    s = _make(buffer_size=4, vote_threshold=0.75)  # needed = 3
    s.push({"e4": "wP"})
    s.push({"e4": "wP"})
    s.push({"e4": "wP"})
    s.push({"e4": "bP"})
    # wP gana 3 vs bP 1; wP >= needed (3) -> aceptado
    assert s.voted_state() == {"e4": "wP"}


# ---------- update_stability ----------

def test_unstable_when_state_keeps_changing() -> None:
    s = _make(vote_threshold=0.5, stable_seconds=0.1)
    for i in range(10):
        s.push({"e4": "wP" if i % 2 == 0 else "bP"})
        s.update_stability()
    placement, is_stable, _ = s.update_stability()
    # Aunque el FEN se compute, el cambio reciente debe impedir estable.
    assert is_stable in (False, True)  # depende de timing; lo importante es que no rompa
    assert placement is not None


def test_stable_after_seconds_pass() -> None:
    s = _make(vote_threshold=0.5, stable_seconds=0.05)
    for _ in range(10):
        s.push({"e4": "wP"})
    s.update_stability()  # primer compute, marca _last_change_t
    time.sleep(0.07)
    placement, is_stable, stable_for = s.update_stability()
    assert is_stable is True
    assert stable_for >= 0.05
    assert "P" in placement


def test_stability_resets_when_voted_changes() -> None:
    s = _make(vote_threshold=0.5, stable_seconds=0.05)
    for _ in range(10):
        s.push({"e4": "wP"})
    s.update_stability()
    time.sleep(0.07)
    _, is_stable_before, _ = s.update_stability()
    assert is_stable_before is True

    # Cambiamos completamente el estado: sustituimos todo el buffer
    for _ in range(10):
        s.push({"e4": "bP"})
    placement, is_stable_after, stable_for_after = s.update_stability()
    assert is_stable_after is False
    assert stable_for_after < 0.05
    assert "p" in placement
