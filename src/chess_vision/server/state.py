"""Estado compartido entre el hilo del pipeline y los endpoints HTTP.

El hilo del pipeline escribe los frames JPEG codificados y el dict de estado
bajo `lock`. Los endpoints leen ese estado para servirlo. Los comandos
provenientes de la API se encolan en `command_queue` y los drena el pipeline
al inicio de cada `step()` para evitar reentrancia.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Dict, Optional


class SharedState:
    """Contenedor de estado entre el hilo del pipeline y la API."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.latest_orig_jpeg: Optional[bytes] = None
        self.latest_board_jpeg: Optional[bytes] = None
        self.latest_state: Dict[str, Any] = {}
        self.command_queue: "queue.Queue[Callable]" = queue.Queue()
        self.shutdown = threading.Event()

    def push_command(self, fn: Callable) -> None:
        """Encola una función `fn(pipeline)` para ejecutar en el hilo del pipeline."""
        self.command_queue.put(fn)

    def snapshot_state(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.latest_state)

    def get_orig_jpeg(self) -> Optional[bytes]:
        # Lectura atómica de un bytes inmutable; no requiere lock.
        return self.latest_orig_jpeg

    def get_board_jpeg(self) -> Optional[bytes]:
        return self.latest_board_jpeg
