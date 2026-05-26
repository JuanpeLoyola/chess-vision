"""Tests para chess_vision.chess.game_tracker."""

from __future__ import annotations

import chess
import pytest

from chess_vision.chess.game_tracker import GameTracker, default_pgn_path


INITIAL_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_starts_in_initial_position() -> None:
    t = GameTracker()
    assert t.current_placement() == INITIAL_PLACEMENT
    assert t.side_to_move() == "w"
    assert t.in_sync is True


def test_apply_first_move_e4() -> None:
    t = GameTracker()
    after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"
    move = t.try_apply_position(after_e4)
    assert move is not None
    assert move.uci() == "e2e4"
    assert t.side_to_move() == "b"
    assert t.in_sync is True


def test_same_position_returns_none_but_in_sync() -> None:
    t = GameTracker()
    move = t.try_apply_position(INITIAL_PLACEMENT)
    assert move is None
    assert t.in_sync is True
    assert t.side_to_move() == "w"


def test_unreachable_position_marks_out_of_sync() -> None:
    t = GameTracker()
    nonsense = "8/8/8/8/8/8/8/4K2k"  # imposible desde inicial
    move = t.try_apply_position(nonsense)
    assert move is None
    assert t.in_sync is False
    # El estado interno no avanza
    assert t.current_placement() == INITIAL_PLACEMENT


def test_castling_short() -> None:
    t = GameTracker()
    # Llegar a posición donde blancas pueden enrocar corto
    setup = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]
    for uci in setup:
        t.board.push(chess.Move.from_uci(uci))
    # Ahora blancas hacen O-O: rey g1, torre f1
    after_castle = t.board.board_fen()
    t.board.push(chess.Move.from_uci("e1g1"))
    target_after_castle = t.board.board_fen()
    t.board.pop()
    assert after_castle != target_after_castle  # sanity

    move = t.try_apply_position(target_after_castle)
    assert move is not None
    assert move.uci() == "e1g1"
    assert t.in_sync is True


def test_promotion_inferred() -> None:
    t = GameTracker("8/P7/8/8/8/8/8/4K2k w - - 0 1")
    # Promoción de a7-a8 a Q
    target = t.board.copy()
    target.push(chess.Move.from_uci("a7a8q"))
    move = t.try_apply_position(target.board_fen())
    assert move is not None
    assert move.promotion == chess.QUEEN


def test_toggle_turn() -> None:
    t = GameTracker()
    assert t.side_to_move() == "w"
    t.toggle_turn()
    assert t.side_to_move() == "b"
    t.toggle_turn()
    assert t.side_to_move() == "w"


def test_rebase_to_arbitrary_position() -> None:
    t = GameTracker()
    t.try_apply_position("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")  # e4
    assert len(t.move_history_uci()) == 1

    new_placement = "8/8/8/3k4/8/3K4/8/8"
    t.rebase_to(new_placement, side_to_move="b")
    assert t.current_placement() == new_placement
    assert t.side_to_move() == "b"
    assert t.move_history_uci() == []
    assert t.in_sync is True


def test_to_pgn_contains_moves_in_san() -> None:
    t = GameTracker()
    t.try_apply_position("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")  # e4
    t.try_apply_position("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR")  # e5
    pgn = t.to_pgn()
    assert "1. e4" in pgn
    assert "e5" in pgn


def test_save_pgn_writes_file(tmp_path) -> None:
    t = GameTracker()
    t.try_apply_position("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")
    out = tmp_path / "test.pgn"
    t.save_pgn(out)
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "e4" in content


def test_default_pgn_path_uses_directory() -> None:
    p = default_pgn_path()
    assert p.parent.name == "partidas"
    assert p.name.startswith("partida_")
    assert p.suffix == ".pgn"


def test_castling_rights_dict_initial_position() -> None:
    t = GameTracker()
    assert t.castling_rights_dict() == {"K": True, "Q": True, "k": True, "q": True}


def test_set_castling_rights_disables_short_castle() -> None:
    """Disable white kingside; the O-O posición ya no debe ser aplicable."""
    t = GameTracker()
    setup = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]
    for uci in setup:
        t.board.push(chess.Move.from_uci(uci))

    # Calculamos placement tras O-O sin tocar el tracker
    sim = t.board.copy()
    sim.push(chess.Move.from_uci("e1g1"))
    target_after_castle = sim.board_fen()

    # Quitamos el derecho de enroque corto blanco
    t.set_castling_rights(False, True, True, True)
    assert t.castling_rights_dict() == {"K": False, "Q": True, "k": True, "q": True}

    move = t.try_apply_position(target_after_castle)
    assert move is None
    assert t.in_sync is False


def test_set_castling_rights_persists_in_fen() -> None:
    t = GameTracker()
    t.set_castling_rights(True, False, False, True)
    fen = t.current_fen().split(" ")[2]
    assert "K" in fen
    assert "Q" not in fen
    assert "k" not in fen
    assert "q" in fen


def test_en_passant_allowed_default_true() -> None:
    t = GameTracker()
    assert t.en_passant_allowed() is True


def _play_through_placements(t: GameTracker, ucis: list[str]) -> None:
    """Reproduce una secuencia UCI alimentando placements al tracker."""
    sim = chess.Board(t.board.fen())
    for uci in ucis:
        sim.push(chess.Move.from_uci(uci))
        applied = t.try_apply_position(sim.board_fen())
        assert applied is not None, f"no aplicó {uci}"


def test_set_en_passant_allowed_false_blocks_capture() -> None:
    """Tras un doble peón, una captura al paso no debe aplicar si está deshabilitada."""
    t = GameTracker()
    _play_through_placements(t, ["e2e4", "e7e6", "e4e5", "d7d5"])

    # Construimos placement tras la captura ep en un board paralelo
    sim = t.board.copy()
    ep_move = chess.Move.from_uci("e5d6")
    assert sim.is_en_passant(ep_move)
    sim.push(ep_move)
    target = sim.board_fen()

    t.set_en_passant_allowed(False)
    assert t.en_passant_allowed() is False

    move = t.try_apply_position(target)
    assert move is None  # ep capture no es candidata legal
    assert t.in_sync is False


def test_set_en_passant_allowed_re_enable() -> None:
    """Reactivar en passant tras un doble peón debe regenerar ep_square."""
    t = GameTracker()
    t.set_en_passant_allowed(False)
    t.set_en_passant_allowed(True)
    assert t.en_passant_allowed() is True
    _play_through_placements(t, ["e2e4", "e7e6", "e4e5", "d7d5"])
    assert t.board.ep_square is not None


def test_full_short_game_sequence() -> None:
    """Simula una partida corta completa, alimentando placements consecutivos."""
    t = GameTracker()
    moves_uci = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
    expected_history = []
    sim = chess.Board()
    for uci in moves_uci:
        sim.push(chess.Move.from_uci(uci))
        applied = t.try_apply_position(sim.board_fen())
        assert applied is not None, f"no aplicó {uci}"
        assert applied.uci() == uci
        expected_history.append(uci)
    assert t.move_history_uci() == expected_history
    assert t.side_to_move() == "w"  # tras 6 jugadas, vuelve a blancas
