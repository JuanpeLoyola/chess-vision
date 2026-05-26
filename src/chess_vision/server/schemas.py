"""Modelos Pydantic para el contrato HTTP del servidor."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class CommandRequest(BaseModel):
    action: str = Field(..., description="Nombre del comando a ejecutar")
    params: Optional[Dict[str, Any]] = None


class CornerClickRequest(BaseModel):
    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)


class CastlingRights(BaseModel):
    K: bool = True
    Q: bool = True
    k: bool = True
    q: bool = True


class StateResponse(BaseModel):
    status: str
    fen: str
    last_move: str
    suggestion: str
    eval: Optional[float]
    is_stable: bool
    in_sync: bool
    side_to_move: str
    moves: int
    show_bboxes: bool
    corners_locked: bool
    castling_rights: CastlingRights
    en_passant_allowed: bool


class SettingsRequest(BaseModel):
    """Ajustes parciales aplicados en caliente al pipeline."""

    allow_castling: Optional[bool] = None
    allow_en_passant: Optional[bool] = None
    castling_rights: Optional[CastlingRights] = None


class CommandResponse(BaseModel):
    ok: bool
    detail: Optional[str] = None
