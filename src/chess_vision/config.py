"""Carga y estructura de configuración del sistema.

Lee los parámetros desde config/config.yml y los expone como un dataclass
tipado (AppConfig) para que el resto del paquete tenga acceso con autocompletado
y validación de tipos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml

from chess_vision.types import PieceCode

# Resolves to <repo_root>/config/config.yml under the src/ layout
# (this file lives at <repo_root>/src/chess_vision/config.py).
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yml"


@dataclass(slots=True)
class AppConfig:
    """Parámetros configurables del pipeline de visión de ajedrez."""

    yolo_model_path: str
    stockfish_path: str
    camera_id: int
    camera_width: int
    camera_height: int
    board_size_px: int
    buffer_size: int
    vote_threshold: float
    stable_seconds: float
    stockfish_time_limit_s: float
    log_level: str = "INFO"
    log_file: str = ""
    yolo_conf_threshold: float = 0.5
    advisor_cooldown_s: float = 0.75
    bbox_anchor_y: float = 0.9
    motion_threshold: float = 2.0
    auto_detect_corners: bool = True
    enforce_kings: bool = False
    king_candidate_pieces: List[str] = field(default_factory=lambda: ["Q"])
    class_id_to_piece: Dict[int, PieceCode] = field(default_factory=dict)


def load_config(path: Path = _DEFAULT_CONFIG_PATH) -> AppConfig:
    """Lee config/config.yml y devuelve un AppConfig con todos los parámetros."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return AppConfig(**data)
