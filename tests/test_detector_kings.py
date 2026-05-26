"""Tests para la regla 'un rey por color' en detections_to_board_state."""

from __future__ import annotations

from chess_vision.vision.detector import detections_to_board_state


def test_no_enforcement_keeps_raw_state() -> None:
    dets = [("e8", "bQ", 0.9), ("d8", "bQ", 0.8)]
    state = detections_to_board_state(dets, enforce_kings=False)
    assert state == {"e8": "bQ", "d8": "bQ"}


def test_zero_kings_promotes_highest_conf_queen() -> None:
    """0 reyes, 2 reinas -> la reina de mayor confianza pasa a rey."""
    dets = [("e8", "bQ", 0.6), ("d8", "bQ", 0.9)]
    state = detections_to_board_state(dets, enforce_kings=True)
    assert state["d8"] == "bK"  # mayor confianza -> rey
    assert state["e8"] == "bQ"


def test_two_kings_demotes_lowest_to_queen() -> None:
    dets = [("e8", "bK", 0.9), ("d8", "bK", 0.5)]
    state = detections_to_board_state(dets, enforce_kings=True)
    assert state["e8"] == "bK"   # mayor confianza se queda como rey
    assert state["d8"] == "bQ"   # el otro pasa a reina


def test_single_king_unchanged() -> None:
    dets = [("e8", "bK", 0.9), ("d8", "bQ", 0.8)]
    state = detections_to_board_state(dets, enforce_kings=True)
    assert state["e8"] == "bK"
    assert state["d8"] == "bQ"


def test_no_king_no_queen_leaves_color_untouched() -> None:
    """Sin reyes ni reinas no se puede inventar un rey."""
    dets = [("a8", "bR", 0.9), ("h8", "bR", 0.8)]
    state = detections_to_board_state(dets, enforce_kings=True)
    assert "bK" not in state.values()


def test_both_colors_enforced_independently() -> None:
    dets = [
        ("e1", "wQ", 0.9), ("d1", "wQ", 0.7),   # blancas: 0 reyes
        ("e8", "bK", 0.9), ("d8", "bK", 0.6),   # negras: 2 reyes
    ]
    state = detections_to_board_state(dets, enforce_kings=True)
    assert state["e1"] == "wK"   # reina blanca de mayor conf -> rey
    assert state["d1"] == "wQ"
    assert state["e8"] == "bK"   # rey negro de mayor conf se queda
    assert state["d8"] == "bQ"   # el otro -> reina


def test_highest_confidence_per_square_still_applies() -> None:
    """El colapso por confianza por casilla sigue funcionando con enforce."""
    dets = [("e8", "bQ", 0.4), ("e8", "bK", 0.9)]
    state = detections_to_board_state(dets, enforce_kings=True)
    assert state["e8"] == "bK"


# ---------- promoción desde candidatos configurables (reina/alfil) ----------


def test_bishop_not_promoted_with_default_candidates() -> None:
    """Por defecto solo la reina es candidata: un alfil no se promueve."""
    dets = [("e8", "bB", 0.9)]
    state = detections_to_board_state(dets, enforce_kings=True)
    assert "bK" not in state.values()
    assert state["e8"] == "bB"


def test_bishop_promoted_when_in_candidate_list() -> None:
    """0 reyes, un alfil, con candidatos [Q, B] -> el alfil pasa a rey."""
    dets = [("e8", "bB", 0.9)]
    state = detections_to_board_state(
        dets, enforce_kings=True, king_candidate_pieces=["Q", "B"]
    )
    assert state["e8"] == "bK"


def test_highest_confidence_candidate_wins_across_types() -> None:
    """Entre reina y alfil candidatos, gana el de mayor confianza."""
    dets = [("d8", "bQ", 0.6), ("c8", "bB", 0.95)]
    state = detections_to_board_state(
        dets, enforce_kings=True, king_candidate_pieces=["Q", "B"]
    )
    assert state["c8"] == "bK"   # alfil con mayor confianza -> rey
    assert state["d8"] == "bQ"   # la reina se queda


def test_bishop_promotion_independent_per_color() -> None:
    dets = [
        ("e1", "wB", 0.8),   # blancas: 0 reyes, un alfil
        ("e8", "bK", 0.9),   # negras: rey correcto
    ]
    state = detections_to_board_state(
        dets, enforce_kings=True, king_candidate_pieces=["Q", "B"]
    )
    assert state["e1"] == "wK"
    assert state["e8"] == "bK"
