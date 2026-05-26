"""Tests del servidor FastAPI (sin cámara ni YOLO).

Validamos el contrato HTTP usando un `SharedState` mockeado: enqueue de
comandos, snapshot de estado, y respuestas JSON. No arrancamos el hilo del
pipeline; simulamos el estado escribiendo directamente en `SharedState`.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from chess_vision.server.api import create_app
from chess_vision.server.state import SharedState


def _client_with_state(initial_state: dict | None = None) -> tuple[TestClient, SharedState]:
    shared = SharedState()
    if initial_state is not None:
        with shared.lock:
            shared.latest_state = initial_state
    app = create_app(shared)
    return TestClient(app), shared


def test_state_returns_503_when_pipeline_not_ready() -> None:
    client, _ = _client_with_state(None)
    r = client.get("/api/state")
    assert r.status_code == 503


def test_state_returns_snapshot_when_ready() -> None:
    state = {
        "status": "Board stable",
        "fen": "8/8/8/8/8/8/8/8 w - - 0 1",
        "last_move": "e2e4",
        "suggestion": "f1c4",
        "eval": 0.2,
        "is_stable": True,
        "in_sync": True,
        "side_to_move": "w",
        "moves": 1,
        "show_bboxes": False,
        "corners_locked": True,
        "castling_rights": {"K": True, "Q": True, "k": True, "q": True},
        "en_passant_allowed": True,
    }
    client, _ = _client_with_state(state)
    r = client.get("/api/state")
    assert r.status_code == 200
    assert r.json() == state


def test_post_command_known_action_enqueues() -> None:
    client, shared = _client_with_state({})
    r = client.post("/api/command", json={"action": "toggle_turn"})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert shared.command_queue.qsize() == 1


def test_post_command_unknown_action_400() -> None:
    client, _ = _client_with_state({})
    r = client.post("/api/command", json={"action": "fly_to_the_moon"})
    assert r.status_code == 400


def test_post_command_all_known_actions_accepted() -> None:
    client, shared = _client_with_state({})
    actions = [
        "toggle_turn",
        "toggle_bboxes",
        "rebase",
        "reset",
        "redetect_corners",
        "save_pgn",
    ]
    for a in actions:
        r = client.post("/api/command", json={"action": a})
        assert r.status_code == 200, a
    assert shared.command_queue.qsize() == len(actions)


def test_post_corner_enqueues_with_coords() -> None:
    client, shared = _client_with_state({})
    r = client.post("/api/corners", json={"x": 100, "y": 200})
    assert r.status_code == 200
    assert "100" in r.json()["detail"]
    assert shared.command_queue.qsize() == 1


def test_post_corner_rejects_negative_coords() -> None:
    client, _ = _client_with_state({})
    r = client.post("/api/corners", json={"x": -1, "y": 0})
    assert r.status_code == 422


def test_command_callable_receives_pipeline() -> None:
    """Verifica que la función encolada llama al método correcto del pipeline."""
    client, shared = _client_with_state({})
    client.post("/api/command", json={"action": "toggle_bboxes"})
    fn = shared.command_queue.get_nowait()

    class FakePipeline:
        def __init__(self) -> None:
            self.toggled = False

        def toggle_bboxes(self) -> None:
            self.toggled = True

    fake = FakePipeline()
    fn(fake)
    assert fake.toggled is True


def test_post_settings_partial_payload_enqueues() -> None:
    client, shared = _client_with_state({})
    r = client.post("/api/settings", json={"allow_castling": False})
    assert r.status_code == 200
    assert shared.command_queue.qsize() == 1


def test_post_settings_empty_payload_returns_400() -> None:
    client, _ = _client_with_state({})
    r = client.post("/api/settings", json={})
    assert r.status_code == 400


def test_post_settings_callable_invokes_apply_settings() -> None:
    client, shared = _client_with_state({})
    client.post(
        "/api/settings",
        json={"allow_en_passant": False, "castling_rights": {"K": True, "Q": False, "k": True, "q": False}},
    )
    fn = shared.command_queue.get_nowait()

    class FakePipeline:
        def __init__(self) -> None:
            self.payload: dict | None = None

        def apply_settings(self, payload: dict) -> None:
            self.payload = payload

    fake = FakePipeline()
    fn(fake)
    assert fake.payload is not None
    assert fake.payload["allow_en_passant"] is False
    assert fake.payload["castling_rights"] == {"K": True, "Q": False, "k": True, "q": False}


def test_corner_callable_receives_xy() -> None:
    client, shared = _client_with_state({})
    client.post("/api/corners", json={"x": 42, "y": 84})
    fn = shared.command_queue.get_nowait()

    class FakePipeline:
        def __init__(self) -> None:
            self.clicks: list[tuple[int, int]] = []

        def add_corner_click(self, x: int, y: int) -> None:
            self.clicks.append((x, y))

    fake = FakePipeline()
    fn(fake)
    assert fake.clicks == [(42, 84)]
