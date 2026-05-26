# Chess Vision

Sistema de visión artificial que, con una cámara apuntando a un tablero de ajedrez físico, reconstruye la posición en **FEN**, sigue la partida jugada a jugada y consulta a **Stockfish** la mejor jugada en tiempo real. Al cerrar, exporta la partida a **PGN**.

## Pipeline

```
cámara → rectificación (homografía a vista cenital)
       → detección de piezas (YOLO26)
       → estabilización temporal (votación por mayoría)
       → tracking de la partida (python-chess)
       → mejor jugada (Stockfish)
```

## Estructura del repositorio

```
src/chess_vision/
├── config.py, types.py, logging_setup.py
├── pipeline.py            # bucle visión + ajedrez (núcleo)
├── app.py                 # entrypoint modo ventanas (OpenCV)
├── vision/
│   ├── geometry.py        # esquinas, homografía, mapeo xy→casilla
│   └── detector.py        # YOLO + colapso a estado del tablero
├── chess/
│   ├── fen.py             # estado del tablero → FEN
│   ├── stabilizer.py      # buffer deslizante + votación
│   ├── advisor.py         # wrapper UCI de Stockfish
│   └── game_tracker.py    # deduce jugadas, turno, enroque, PGN
├── ui/hud.py              # rejilla, HUD, flecha de jugada, bboxes
└── server/                # modo web (FastAPI): api, web, state, schemas
config/config.yml          # parámetros configurables
tests/                     # suite pytest
main.py                    # entrypoint
Dockerfile, docker-compose.yml
```

## Requisitos

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) (gestor de entorno)
- Stockfish: `sudo apt install stockfish`
- Un modelo YOLO26 de 12 clases (`.pt`) en la ruta de `yolo_model_path`. Los pesos **no se versionan**.

## Instalación

```bash
uv sync
```

## Ejecución

```bash
uv run chess-vision        # modo ventanas (OpenCV, local)
uv run chess-vision-web    # modo web → http://127.0.0.1:8000
```

Con Docker (solo modo web):

```bash
docker compose up --build
```

### Controles (modo ventanas)

`q` salir · `r` reset · `a` re-detectar esquinas · `b` bounding boxes · `t` cambiar turno · `n` rebase a la posición actual · `s` guardar PGN

## Configuración

Todo en `config/config.yml`. Lo más relevante:

| Parámetro | Para qué |
|---|---|
| `yolo_model_path` | Ruta al modelo `.pt` |
| `camera_id` | Índice de la cámara (`ls /dev/video*`) |
| `stockfish_path` | Ruta al binario de Stockfish |
| `class_id_to_piece` | Mapeo id de clase YOLO → pieza |
| `enforce_kings` / `king_candidate_pieces` | Fuerza un rey por color para que el motor no rechace la posición ante confusiones del modelo |

## Tests

```bash
uv run pytest
```
