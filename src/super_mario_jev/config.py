"""Global configuration for physics, viewport, HUD, and local System One (Jev) backends."""

from __future__ import annotations

from dataclasses import dataclass

# Tile & World Dimensions (16px logical retro grid rendered at 2x = 32px on screen)
TILE_SIZE: int = 32
LEVEL_HEIGHT_TILES: int = 15
GROUND_ROW: int = 13  # Rows 13 and 14 are solid ground unless a pit exists

# Viewport & Window Layout
GAME_VIEW_WIDTH: int = 800
GAME_VIEW_HEIGHT: int = LEVEL_HEIGHT_TILES * TILE_SIZE  # 480 px
HUD_PANEL_WIDTH: int = 340
TOP_BAR_HEIGHT: int = 44
WINDOW_WIDTH: int = GAME_VIEW_WIDTH + HUD_PANEL_WIDTH  # 1140 px
WINDOW_HEIGHT: int = GAME_VIEW_HEIGHT + TOP_BAR_HEIGHT  # 524 px

# Fixed-timestep Physics (60 FPS)
FPS: int = 60
DT: float = 1.0 / FPS

GRAVITY: float = 1850.0  # px / s^2
GRAVITY_HOLD_JUMP: float = 980.0  # Lower gravity while jump held and moving upward
MAX_FALL_SPEED: float = 680.0  # px / s
WALK_ACCEL: float = 1350.0
RUN_ACCEL: float = 1750.0
FRICTION: float = 1400.0
AIR_ACCEL: float = 1100.0
MAX_WALK_SPEED: float = 215.0
MAX_RUN_SPEED: float = 295.0
JUMP_VELOCITY: float = -590.0  # Enough height to cleanly clear 4-tile pipes (~135px apex with hold)
STOMP_BOUNCE_VELOCITY: float = -380.0

ENEMY_SPEED: float = 68.0
SHELL_SPEED: float = 310.0
POWERUP_SPEED: float = 95.0

LEVEL_TIME_LIMIT: float = 300.0  # seconds


@dataclass(slots=True)
class RuntimeConfig:
    """CLI & runtime configuration for running the game and System One agent."""

    backend: str = "auto"  # auto | ollama | local-neural | local-fast
    mode: str = "structured"  # structured | vision
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "tev1:0.8b"
    ollama_timeout: float = 2.0
    auto_play: bool = True
    show_vision_boxes: bool = True
    headless: bool = False
    sync_decisions: bool = False  # If True, wait for each Jev decision before stepping
    decision_interval_frames: int = 3  # Re-query frequency in frames (at 60Hz -> 20Hz)
    max_seconds: float = 120.0
    seed: int = 42
    record_gif: str | None = None
    screenshot_dir: str | None = None
