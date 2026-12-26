"""Dynamic game entities (Hero, Walker & Shell enemies, Powerups, Coins, Particles)."""

from __future__ import annotations

from dataclasses import dataclass

from super_mario_jev.config import ENEMY_SPEED, POWERUP_SPEED, TILE_SIZE


@dataclass(slots=True)
class Player:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    big: bool = False
    facing_right: bool = True
    on_ground: bool = False
    alive: bool = True
    invincible_timer: float = 0.0
    anim_timer: float = 0.0
    jump_held: bool = False
    coyote_timer: float = 0.0

    @property
    def width(self) -> float:
        return 26.0 if self.big else 22.0

    @property
    def height(self) -> float:
        return 42.0 if self.big else 28.0

    @property
    def center_x(self) -> float:
        return self.x + self.width * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.height * 0.5

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def right(self) -> float:
        return self.x + self.width


@dataclass(slots=True)
class Enemy:
    kind: str  # "walker" | "shell"
    x: float
    y: float
    vx: float = -ENEMY_SPEED
    vy: float = 0.0
    width: float = 26.0
    height: float = 24.0
    alive: bool = True
    active: bool = False
    squashed_timer: float = 0.0
    shell_state: str = "walking"  # walking | tucked | sliding
    anim_timer: float = 0.0

    @property
    def center_x(self) -> float:
        return self.x + self.width * 0.5

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def right(self) -> float:
        return self.x + self.width


@dataclass(slots=True)
class Powerup:
    x: float
    y: float
    vx: float = POWERUP_SPEED
    vy: float = 0.0
    width: float = 24.0
    height: float = 22.0
    collected: bool = False
    emerge_target_y: float = 0.0
    emerging: bool = True

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height


@dataclass(slots=True)
class FloatingCoin:
    x: float
    y: float
    collected: bool = False
    size: float = 20.0

    @property
    def center_x(self) -> float:
        return self.x + self.size * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.size * 0.5


@dataclass(slots=True)
class PopEffect:
    x: float
    y: float
    vy: float
    text: str
    color: tuple[int, int, int]
    timer: float = 0.75


def rects_overlap(
    ax: float,
    ay: float,
    aw: float,
    ah: float,
    bx: float,
    by: float,
    bw: float,
    bh: float,
) -> bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def tile_pixel_rect(col: int, row: int) -> tuple[float, float, float, float]:
    return (col * TILE_SIZE, row * TILE_SIZE, float(TILE_SIZE), float(TILE_SIZE))
