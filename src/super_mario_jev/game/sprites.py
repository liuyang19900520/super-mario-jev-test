"""100% original procedural pixel-art sprite generator (zero copyrighted assets).

Every sprite is generated at runtime from small geometric pixel matrices and a
deliberately color-separated retro palette so both human players and our pure-RGB
Vision Mode (`perception/vision.py`) enjoy crisp, high-contrast graphics.
"""

from __future__ import annotations

import pygame

from super_mario_jev.config import TILE_SIZE

# Distinct RGB palette (also referenced by pure-RGB vision detector)
SKY_COLOR = (107, 148, 252)
CLOUD_WHITE = (242, 248, 255)
CLOUD_SHADOW = (204, 224, 252)
HILL_LIGHT = (128, 206, 158)
HILL_DARK = (98, 174, 130)

HERO_RED = (232, 34, 34)
HERO_RED_DARK = (170, 20, 20)
HERO_BLUE = (42, 92, 224)
HERO_SKIN = (252, 208, 164)
HERO_BOOT = (104, 58, 24)
HERO_GOLD = (252, 220, 64)

WALKER_PLUM = (158, 38, 138)
WALKER_PLUM_DARK = (106, 20, 92)
WALKER_FACE = (246, 226, 194)
WALKER_DARK = (32, 22, 30)

SHELL_CYAN = (20, 194, 210)
SHELL_CYAN_DARK = (12, 128, 146)
SHELL_BELLY = (248, 214, 92)

PIPE_GREEN = (34, 180, 56)
PIPE_LIGHT = (118, 234, 108)
PIPE_DARK = (14, 108, 30)

GROUND_BASE = (196, 106, 48)
GROUND_TOP = (224, 142, 74)
GROUND_DARK = (112, 52, 22)

BRICK_BASE = (188, 90, 38)
BRICK_LIGHT = (218, 124, 68)
BRICK_MORTAR = (104, 46, 18)

QBLOCK_GOLD = (248, 196, 36)
QBLOCK_LIGHT = (255, 232, 118)
QBLOCK_DARK = (176, 112, 16)

USED_BASE = (140, 112, 86)
USED_DARK = (94, 72, 54)

STAIR_BASE = (156, 136, 116)
STAIR_LIGHT = (194, 176, 156)
STAIR_DARK = (100, 84, 70)

POWERUP_ORANGE = (252, 116, 20)
POWERUP_CREAM = (255, 242, 208)

COIN_GOLD = (255, 214, 36)
COIN_SHINE = (255, 246, 168)
COIN_SHADOW = (196, 136, 16)

FLAG_POLE = (228, 234, 244)
FLAG_ORB = (252, 230, 56)
FLAG_GREEN = (42, 216, 110)

CASTLE_STONE = (172, 162, 154)
CASTLE_DARK = (106, 98, 92)
CASTLE_DOOR = (36, 32, 42)


def _render_pixel_grid(
    grid: list[str],
    palette: dict[str, tuple[int, int, int]],
    scale: int = 2,
) -> pygame.Surface:
    h = len(grid)
    w = len(grid[0])
    surf = pygame.Surface((w * scale, h * scale), pygame.SRCALPHA)
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            color = palette.get(ch)
            if color is not None:
                pygame.draw.rect(surf, color, (x * scale, y * scale, scale, scale))
    return surf


class SpriteBank:
    """Caches all procedurally synthesized pixel sprites for crisp 60 FPS rendering."""

    def __init__(self) -> None:
        self.ground = self._make_ground()
        self.brick = self._make_brick()
        self.qblock_frames = [self._make_qblock(phase) for phase in range(3)]
        self.used_block = self._make_used_block()
        self.stair = self._make_stair()
        self.pipe_tl, self.pipe_tr, self.pipe_bl, self.pipe_br = self._make_pipe_tiles()
        self.hero_small_right = [self._make_hero(big=False, step=s) for s in range(3)]
        self.hero_small_left = [pygame.transform.flip(s, True, False) for s in self.hero_small_right]
        self.hero_small_jump_r = self._make_hero(big=False, step=2, jumping=True)
        self.hero_small_jump_l = pygame.transform.flip(self.hero_small_jump_r, True, False)

        self.hero_big_right = [self._make_hero(big=True, step=s) for s in range(3)]
        self.hero_big_left = [pygame.transform.flip(s, True, False) for s in self.hero_big_right]
        self.hero_big_jump_r = self._make_hero(big=True, step=2, jumping=True)
        self.hero_big_jump_l = pygame.transform.flip(self.hero_big_jump_r, True, False)

        self.walker_frames = [self._make_walker(step=0), self._make_walker(step=1)]
        self.walker_squashed = self._make_walker_squashed()
        self.shell_walk_r = [self._make_shell_enemy(step=0), self._make_shell_enemy(step=1)]
        self.shell_walk_l = [pygame.transform.flip(s, True, False) for s in self.shell_walk_r]
        self.shell_tucked = self._make_shell_tucked()

        self.mushroom = self._make_mushroom()
        self.coin_frames = [self._make_coin(phase) for phase in range(4)]

    @staticmethod
    def _make_ground() -> pygame.Surface:
        s = pygame.Surface((TILE_SIZE, TILE_SIZE))
        s.fill(GROUND_BASE)
        pygame.draw.rect(s, GROUND_TOP, (0, 0, TILE_SIZE, 5))
        pygame.draw.rect(s, GROUND_DARK, (0, TILE_SIZE - 3, TILE_SIZE, 3))
        pygame.draw.line(s, GROUND_DARK, (0, 15), (TILE_SIZE, 15), 2)
        pygame.draw.line(s, GROUND_DARK, (15, 0), (15, 15), 2)
        pygame.draw.line(s, GROUND_DARK, (24, 15), (24, TILE_SIZE), 2)
        pygame.draw.line(s, GROUND_DARK, (6, 15), (6, TILE_SIZE), 2)
        pygame.draw.rect(s, GROUND_TOP, (2, 7, 10, 2))
        pygame.draw.rect(s, GROUND_TOP, (18, 18, 4, 2))
        return s

    @staticmethod
    def _make_brick() -> pygame.Surface:
        s = pygame.Surface((TILE_SIZE, TILE_SIZE))
        s.fill(BRICK_BASE)
        for y in (0, 10, 21):
            pygame.draw.rect(s, BRICK_LIGHT, (1, y + 1, TILE_SIZE - 2, 2))
            pygame.draw.line(s, BRICK_MORTAR, (0, y), (TILE_SIZE, y), 2)
        pygame.draw.line(s, BRICK_MORTAR, (15, 0), (15, 10), 2)
        pygame.draw.line(s, BRICK_MORTAR, (7, 10), (7, 21), 2)
        pygame.draw.line(s, BRICK_MORTAR, (23, 10), (23, 21), 2)
        pygame.draw.line(s, BRICK_MORTAR, (15, 21), (15, TILE_SIZE), 2)
        pygame.draw.rect(s, BRICK_MORTAR, (0, 0, TILE_SIZE, TILE_SIZE), 2)
        return s

    @staticmethod
    def _make_qblock(phase: int) -> pygame.Surface:
        s = pygame.Surface((TILE_SIZE, TILE_SIZE))
        base = QBLOCK_GOLD if phase != 1 else (255, 214, 62)
        s.fill(base)
        pygame.draw.rect(s, QBLOCK_LIGHT, (2, 2, TILE_SIZE - 4, 3))
        pygame.draw.rect(s, QBLOCK_LIGHT, (2, 2, 3, TILE_SIZE - 4))
        pygame.draw.rect(s, QBLOCK_DARK, (0, 0, TILE_SIZE, TILE_SIZE), 2)
        # Corner rivets
        for rx, ry in ((4, 4), (TILE_SIZE - 7, 4), (4, TILE_SIZE - 7), (TILE_SIZE - 7, TILE_SIZE - 7)):
            pygame.draw.rect(s, QBLOCK_DARK, (rx, ry, 3, 3))
        # Crisp pixel '?' glyph
        q_pts = [
            (11, 7, 10, 3),
            (18, 10, 3, 5),
            (14, 14, 5, 3),
            (14, 17, 3, 3),
            (14, 22, 3, 3),
        ]
        for x, y, w, h in q_pts:
            pygame.draw.rect(s, QBLOCK_DARK, (x + 1, y + 1, w, h))
            pygame.draw.rect(s, (255, 250, 228), (x, y, w, h))
        return s

    @staticmethod
    def _make_used_block() -> pygame.Surface:
        s = pygame.Surface((TILE_SIZE, TILE_SIZE))
        s.fill(USED_BASE)
        pygame.draw.rect(s, USED_DARK, (0, 0, TILE_SIZE, TILE_SIZE), 2)
        for rx, ry in ((4, 4), (TILE_SIZE - 7, 4), (4, TILE_SIZE - 7), (TILE_SIZE - 7, TILE_SIZE - 7)):
            pygame.draw.rect(s, USED_DARK, (rx, ry, 3, 3))
        return s

    @staticmethod
    def _make_stair() -> pygame.Surface:
        s = pygame.Surface((TILE_SIZE, TILE_SIZE))
        s.fill(STAIR_BASE)
        pygame.draw.polygon(s, STAIR_LIGHT, [(0, 0), (TILE_SIZE, 0), (TILE_SIZE - 5, 5), (5, 5), (5, TILE_SIZE - 5), (0, TILE_SIZE)])
        pygame.draw.polygon(s, STAIR_DARK, [(TILE_SIZE, 0), (TILE_SIZE, TILE_SIZE), (0, TILE_SIZE), (5, TILE_SIZE - 5), (TILE_SIZE - 5, TILE_SIZE - 5), (TILE_SIZE - 5, 5)])
        pygame.draw.rect(s, STAIR_BASE, (5, 5, TILE_SIZE - 10, TILE_SIZE - 10))
        pygame.draw.rect(s, (66, 54, 44), (0, 0, TILE_SIZE, TILE_SIZE), 2)
        return s

    @staticmethod
    def _make_pipe_tiles() -> tuple[pygame.Surface, pygame.Surface, pygame.Surface, pygame.Surface]:
        # Top-Left lip
        tl = pygame.Surface((TILE_SIZE, TILE_SIZE))
        tl.fill(PIPE_GREEN)
        pygame.draw.rect(tl, PIPE_LIGHT, (5, 2, 7, TILE_SIZE - 4))
        pygame.draw.rect(tl, PIPE_DARK, (0, 0, TILE_SIZE, 3))
        pygame.draw.rect(tl, PIPE_DARK, (0, 0, 3, TILE_SIZE))
        pygame.draw.rect(tl, PIPE_DARK, (0, TILE_SIZE - 3, TILE_SIZE, 3))

        # Top-Right lip
        tr = pygame.Surface((TILE_SIZE, TILE_SIZE))
        tr.fill(PIPE_GREEN)
        pygame.draw.rect(tr, PIPE_DARK, (TILE_SIZE - 9, 2, 6, TILE_SIZE - 4))
        pygame.draw.rect(tr, PIPE_DARK, (0, 0, TILE_SIZE, 3))
        pygame.draw.rect(tr, PIPE_DARK, (TILE_SIZE - 3, 0, 3, TILE_SIZE))
        pygame.draw.rect(tr, PIPE_DARK, (0, TILE_SIZE - 3, TILE_SIZE, 3))

        # Body-Left
        bl = pygame.Surface((TILE_SIZE, TILE_SIZE), pygame.SRCALPHA)
        pygame.draw.rect(bl, PIPE_GREEN, (3, 0, TILE_SIZE - 3, TILE_SIZE))
        pygame.draw.rect(bl, PIPE_LIGHT, (8, 0, 6, TILE_SIZE))
        pygame.draw.rect(bl, PIPE_DARK, (3, 0, 3, TILE_SIZE))

        # Body-Right
        br = pygame.Surface((TILE_SIZE, TILE_SIZE), pygame.SRCALPHA)
        pygame.draw.rect(br, PIPE_GREEN, (0, 0, TILE_SIZE - 3, TILE_SIZE))
        pygame.draw.rect(br, PIPE_DARK, (TILE_SIZE - 10, 0, 5, TILE_SIZE))
        pygame.draw.rect(br, PIPE_DARK, (TILE_SIZE - 6, 0, 3, TILE_SIZE))
        return tl, tr, bl, br

    @staticmethod
    def _make_hero(big: bool, step: int, jumping: bool = False) -> pygame.Surface:
        pal = {
            "R": HERO_RED,
            "D": HERO_RED_DARK,
            "B": HERO_BLUE,
            "S": HERO_SKIN,
            "K": (32, 24, 24),
            "T": HERO_BOOT,
            "G": HERO_GOLD,
        }
        if not big:
            if jumping:
                grid = [
                    "...RRRRRR...",
                    "..RRRRRRRR..",
                    "..KKSSSK....",
                    ".KSSKSSSK...",
                    ".KSSSSSSS...",
                    "..SSSSSS....",
                    ".RRBRRRBRR..",
                    "RRRBBBBBRRR.",
                    "SSSBBBBBGSS.",
                    "..BBBBBBBB..",
                    ".TBB....BBT.",
                    "TTT......TTT",
                ]
            elif step == 1:
                grid = [
                    "...RRRRRR...",
                    "..RRRRRRRR..",
                    "..KKSSSK....",
                    ".KSSKSSSK...",
                    ".KSSSSSSS...",
                    "..SSSSSS....",
                    "..RRBRRBR...",
                    ".RRRBBBBRR..",
                    ".SSBBBBBGSS.",
                    "..BBBBBBBB..",
                    "..TTT..TTT..",
                    ".TTT....TTT.",
                ]
            else:
                grid = [
                    "...RRRRRR...",
                    "..RRRRRRRR..",
                    "..KKSSSK....",
                    ".KSSKSSSK...",
                    ".KSSSSSSS...",
                    "..SSSSSS....",
                    "..RRBRRBR...",
                    "..RRBBBBRR..",
                    "..SBBBBGGS..",
                    "..BBBBBBBB..",
                    "...TT..TT...",
                    "..TTT..TTT..",
                ]
            return _render_pixel_grid(grid, pal, scale=2)

        # Big hero (14 x 23 logical -> 28 x 46 px)
        legs = (
            [
                "..TT......TT..",
                ".TTT......TTT.",
                "TTTT......TTTT",
            ]
            if jumping
            else (
                [
                    "...TTT..TTT...",
                    "..TTTT..TTTT..",
                    ".TTTT....TTTT.",
                ]
                if step == 1
                else [
                    "...TTT..TTT...",
                    "...TTT..TTT...",
                    "..TTTT..TTTT..",
                ]
            )
        )
        grid = [
            "....RRRRRR....",
            "...RRRRRRRR...",
            "..RRRRRRRRRR..",
            "...KKKSSSK....",
            "..KSSKSSSKK...",
            "..KSSSSSSSS...",
            "..KKSSSSSS....",
            "...SSSSSSS....",
            "..RRRBRRBRRR..",
            ".RRRRBBBBBRRR.",
            ".RRRRBBBBBRRR.",
            ".SSSBBBBBBSSS.",
            ".SSBBGBBGBBSS.",
            "..BBBBBBBBBB..",
            "..BBBBBBBBBB..",
            "..BBBB..BBBB..",
            "..BBB....BBB..",
            *legs,
        ]
        return _render_pixel_grid(grid, pal, scale=2)

    @staticmethod
    def _make_walker(step: int) -> pygame.Surface:
        pal = {
            "P": WALKER_PLUM,
            "D": WALKER_PLUM_DARK,
            "F": WALKER_FACE,
            "K": WALKER_DARK,
            "W": (255, 255, 255),
        }
        feet = (
            [
                "..KKK....KK...",
                ".KKKK....KKK..",
            ]
            if step == 0
            else [
                "...KK....KKK..",
                "..KKK....KKKK.",
            ]
        )
        grid = [
            "....PPPPPP....",
            "..PPPPPPPPPP..",
            ".PPDPPPPPDPPP.",
            ".PPPPPPPPPPPP.",
            "PPPWWPPPPWWPPP",
            "PPPWKPPPPKWPPP",
            "PPPPPPPPPPPPPP",
            ".DDDDDDDDDDDD.",
            "...FFFFFFFF...",
            "...FFFFFFFF...",
            "....FFFFFF....",
            *feet,
        ]
        return _render_pixel_grid(grid, pal, scale=2)

    @staticmethod
    def _make_walker_squashed() -> pygame.Surface:
        pal = {"P": WALKER_PLUM, "D": WALKER_PLUM_DARK, "F": WALKER_FACE, "K": WALKER_DARK}
        grid = [
            ".PPPPPPPPPPPP.",
            "PPPDPPPPPDPPPP",
            "DDDDDDDDDDDDDD",
            "..FFFFKKFFFF..",
        ]
        return _render_pixel_grid(grid, pal, scale=2)

    @staticmethod
    def _make_shell_enemy(step: int) -> pygame.Surface:
        pal = {
            "C": SHELL_CYAN,
            "D": SHELL_CYAN_DARK,
            "Y": SHELL_BELLY,
            "K": (26, 26, 36),
            "W": (255, 255, 255),
        }
        feet = ["..YY.....YY...", ".YYY.....YYY.."] if step == 0 else ["...YY...YY....", "..YYY...YYY..."]
        grid = [
            "........YYY...",
            ".......YWWKY..",
            "....CCCYYYYY..",
            "..CCCCCCYYY...",
            ".CCCDCCCCY....",
            ".CCCCCCCCYY...",
            "CCCCDCCCCYY...",
            "CCCCCCCCYYY...",
            ".DDDDDDDDY....",
            "..YYYYYYYY....",
            *feet,
        ]
        return _render_pixel_grid(grid, pal, scale=2)

    @staticmethod
    def _make_shell_tucked() -> pygame.Surface:
        pal = {"C": SHELL_CYAN, "D": SHELL_CYAN_DARK, "Y": SHELL_BELLY}
        grid = [
            "...CCCCCC...",
            ".CCCCCCCCCC.",
            "CCCDCCCCDCCC",
            "CCCCCCCCCCCC",
            "CCCCCCCCCCCC",
            ".DDDDDDDDDD.",
            "..YYYYYYYY..",
        ]
        return _render_pixel_grid(grid, pal, scale=2)

    @staticmethod
    def _make_mushroom() -> pygame.Surface:
        pal = {"O": POWERUP_ORANGE, "W": (255, 255, 255), "C": POWERUP_CREAM, "K": (72, 42, 22)}
        grid = [
            "....OOOOOO....",
            "..OOOWWWOOOO..",
            ".OOWWWWWWOOOO.",
            "OOWWWWWWOOWWOO",
            "OOOWWWWOOOWWWO",
            "OOOOOOOOOOWWWO",
            "KKKKKKKKKKKKKK",
            "...CCCCCCCC...",
            "...CCKCCKCC...",
            "...CCCCCCCC...",
            "....CCCCCC....",
        ]
        return _render_pixel_grid(grid, pal, scale=2)

    @staticmethod
    def _make_coin(phase: int) -> pygame.Surface:
        s = pygame.Surface((20, 24), pygame.SRCALPHA)
        widths = [16, 12, 6, 12]
        w = widths[phase % 4]
        x = (20 - w) // 2
        pygame.draw.ellipse(s, COIN_SHADOW, (x, 2, w, 20))
        if w > 4:
            pygame.draw.ellipse(s, COIN_GOLD, (x + 1, 3, w - 2, 18))
            pygame.draw.rect(s, COIN_SHINE, (x + max(2, w // 3), 6, max(2, w // 4), 11))
        return s
