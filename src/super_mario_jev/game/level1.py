"""Iconic clean-room Level 1-1 layout built from modular tile coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from super_mario_jev.config import GROUND_ROW, LEVEL_HEIGHT_TILES, TILE_SIZE


class TileType(IntEnum):
    EMPTY = 0
    GROUND = 1
    BRICK = 2
    QUESTION_COIN = 3
    QUESTION_MUSHROOM = 4
    USED_BLOCK = 5
    PIPE_TOP_LEFT = 6
    PIPE_TOP_RIGHT = 7
    PIPE_BODY_LEFT = 8
    PIPE_BODY_RIGHT = 9
    STAIR = 10


SOLID_TILES = frozenset(
    {
        TileType.GROUND,
        TileType.BRICK,
        TileType.QUESTION_COIN,
        TileType.QUESTION_MUSHROOM,
        TileType.USED_BLOCK,
        TileType.PIPE_TOP_LEFT,
        TileType.PIPE_TOP_RIGHT,
        TileType.PIPE_BODY_LEFT,
        TileType.PIPE_BODY_RIGHT,
        TileType.STAIR,
    }
)


@dataclass(slots=True)
class EnemySpawn:
    kind: str  # "walker" | "shell"
    col: int
    row: int


@dataclass(slots=True)
class CoinSpawn:
    col: int
    row: int


@dataclass
class Level1Map:
    width_tiles: int
    height_tiles: int
    tiles: list[list[TileType]]
    enemy_spawns: list[EnemySpawn] = field(default_factory=list)
    coin_spawns: list[CoinSpawn] = field(default_factory=list)
    pits: list[tuple[int, int]] = field(default_factory=list)  # (start_col, end_col_inclusive)
    pipes: list[tuple[int, int]] = field(default_factory=list)  # (left_col, height_tiles)
    flagpole_col: int = 193
    castle_col: int = 199
    spawn_col: float = 3.0

    @property
    def pixel_width(self) -> int:
        return self.width_tiles * TILE_SIZE

    @property
    def pixel_height(self) -> int:
        return self.height_tiles * TILE_SIZE

    @property
    def flagpole_x(self) -> float:
        return self.flagpole_col * TILE_SIZE + TILE_SIZE * 0.5

    def get_tile(self, col: int, row: int) -> TileType:
        if col < 0 or col >= self.width_tiles or row < 0 or row >= self.height_tiles:
            return TileType.EMPTY
        return self.tiles[row][col]

    def set_tile(self, col: int, row: int, tile: TileType) -> None:
        if 0 <= col < self.width_tiles and 0 <= row < self.height_tiles:
            self.tiles[row][col] = tile

    def is_solid(self, col: int, row: int) -> bool:
        if col < 0:
            return True  # Left world boundary
        if col >= self.width_tiles:
            return True  # Right world boundary
        if row < 0:
            return False
        if row >= self.height_tiles:
            return False  # Below pit!
        return self.tiles[row][col] in SOLID_TILES

    def has_ground_at(self, col: int) -> bool:
        if col < 0 or col >= self.width_tiles:
            return False
        return self.tiles[GROUND_ROW][col] == TileType.GROUND


def _place_pipe(tiles: list[list[TileType]], left_col: int, height: int) -> None:
    top_row = GROUND_ROW - height
    tiles[top_row][left_col] = TileType.PIPE_TOP_LEFT
    tiles[top_row][left_col + 1] = TileType.PIPE_TOP_RIGHT
    for r in range(top_row + 1, GROUND_ROW):
        tiles[r][left_col] = TileType.PIPE_BODY_LEFT
        tiles[r][left_col + 1] = TileType.PIPE_BODY_RIGHT


def _place_stairs(
    tiles: list[list[TileType]],
    start_col: int,
    steps: int,
    ascending: bool = True,
    peak_extra_col: bool = False,
) -> None:
    for i in range(steps):
        col = start_col + i
        h = (i + 1) if ascending else (steps - i)
        for dy in range(h):
            tiles[GROUND_ROW - 1 - dy][col] = TileType.STAIR
    if peak_extra_col and ascending:
        col = start_col + steps
        for dy in range(steps):
            tiles[GROUND_ROW - 1 - dy][col] = TileType.STAIR


def build_level1_map() -> Level1Map:
    """Constructs an original, copyright-free World 1-1 inspired side-scrolling course."""
    width = 206
    height = LEVEL_HEIGHT_TILES
    tiles: list[list[TileType]] = [[TileType.EMPTY for _ in range(width)] for _ in range(height)]

    # 1. Ground rows (13 and 14) with 3 classic pits
    pits = [(67, 68), (85, 87), (153, 154)]
    pit_cols: set[int] = set()
    for s, e in pits:
        for c in range(s, e + 1):
            pit_cols.add(c)

    for c in range(width):
        if c not in pit_cols:
            tiles[GROUND_ROW][c] = TileType.GROUND
            tiles[GROUND_ROW + 1][c] = TileType.GROUND

    # 2. Opening & Power-up blocks (Cols 15..24)
    tiles[9][15] = TileType.QUESTION_COIN
    tiles[9][19] = TileType.BRICK
    tiles[9][20] = TileType.QUESTION_MUSHROOM
    tiles[9][21] = TileType.BRICK
    tiles[9][22] = TileType.QUESTION_COIN
    tiles[9][23] = TileType.BRICK
    tiles[5][21] = TileType.QUESTION_COIN

    # 3. Four Progressive Green Pipes (Cols 28..58)
    pipes = [
        (28, 2),
        (37, 3),
        (46, 4),
        (56, 4),
        (163, 2),
    ]
    for p_col, p_h in pipes:
        _place_pipe(tiles, p_col, p_h)

    # 4. Mid-level brick formations & platforms (Cols 74..130)
    tiles[9][74] = TileType.BRICK
    tiles[9][75] = TileType.QUESTION_MUSHROOM
    tiles[9][76] = TileType.BRICK
    for c in range(77, 83):
        tiles[5][c] = TileType.BRICK

    for c in range(90, 94):
        tiles[5][c] = TileType.BRICK
    tiles[9][93] = TileType.QUESTION_COIN

    tiles[9][99] = TileType.BRICK
    tiles[9][100] = TileType.BRICK

    tiles[9][105] = TileType.QUESTION_COIN
    tiles[9][108] = TileType.QUESTION_COIN
    tiles[9][111] = TileType.QUESTION_COIN
    tiles[5][108] = TileType.QUESTION_MUSHROOM

    tiles[9][118] = TileType.BRICK
    for c in range(121, 124):
        tiles[5][c] = TileType.BRICK

    tiles[5][127] = TileType.BRICK
    tiles[5][128] = TileType.QUESTION_COIN
    tiles[5][129] = TileType.QUESTION_COIN
    tiles[5][130] = TileType.BRICK
    tiles[9][128] = TileType.BRICK
    tiles[9][129] = TileType.BRICK

    # 5. Twin Pyramid Staircases & Staircase Pit (Cols 135..160)
    _place_stairs(tiles, start_col=135, steps=4, ascending=True)
    _place_stairs(tiles, start_col=141, steps=4, ascending=False)

    _place_stairs(tiles, start_col=148, steps=4, ascending=True, peak_extra_col=True)
    # Pit 3 sits at cols 153..154 right after peak col 152
    _place_stairs(tiles, start_col=155, steps=4, ascending=False)

    # 6. Pre-finale Brick Strip (Cols 168..171)
    tiles[9][168] = TileType.BRICK
    tiles[9][169] = TileType.BRICK
    tiles[9][170] = TileType.QUESTION_COIN
    tiles[9][171] = TileType.BRICK

    # 7. Grand Finale Ascending Staircase (Cols 177..183) -> leap to Flagpole (Col 193)
    _place_stairs(tiles, start_col=177, steps=6, ascending=True, peak_extra_col=True)
    # Flagpole stone pedestal
    tiles[GROUND_ROW - 1][193] = TileType.STAIR

    # 8. Patrolling Enemies (classic Level 1-1 pacing)
    enemy_spawns = [
        EnemySpawn("walker", 21, GROUND_ROW - 1),
        EnemySpawn("walker", 34, GROUND_ROW - 1),
        EnemySpawn("walker", 43, GROUND_ROW - 1),
        EnemySpawn("walker", 51, GROUND_ROW - 1),
        EnemySpawn("walker", 53, GROUND_ROW - 1),
        EnemySpawn("walker", 79, GROUND_ROW - 1),
        EnemySpawn("walker", 81, GROUND_ROW - 1),
        EnemySpawn("walker", 96, GROUND_ROW - 1),
        EnemySpawn("walker", 98, GROUND_ROW - 1),
        EnemySpawn("shell", 107, GROUND_ROW - 1),
        EnemySpawn("walker", 115, GROUND_ROW - 1),
        EnemySpawn("walker", 117, GROUND_ROW - 1),
        EnemySpawn("walker", 125, GROUND_ROW - 1),
        EnemySpawn("walker", 127, GROUND_ROW - 1),
        EnemySpawn("walker", 170, GROUND_ROW - 1),
        EnemySpawn("walker", 173, GROUND_ROW - 1),
    ]

    # 9. Floating Arcade Bonus Coins (clean jump-arc guides)
    coin_spawns = [
        CoinSpawn(32, 10),
        CoinSpawn(41, 9),
        CoinSpawn(50, 8),
        CoinSpawn(67, 10),
        CoinSpawn(68, 10),
        CoinSpawn(85, 9),
        CoinSpawn(86, 9),
        CoinSpawn(87, 9),
        CoinSpawn(139, 8),
        CoinSpawn(153, 7),
        CoinSpawn(154, 7),
        CoinSpawn(186, 6),
        CoinSpawn(188, 7),
    ]

    return Level1Map(
        width_tiles=width,
        height_tiles=height,
        tiles=tiles,
        enemy_spawns=enemy_spawns,
        coin_spawns=coin_spawns,
        pits=pits,
        pipes=pipes,
        flagpole_col=193,
        castle_col=199,
        spawn_col=3.0,
    )
