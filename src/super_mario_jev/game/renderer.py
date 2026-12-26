"""Pygame desktop renderer with live Jev System One telemetry HUD & Vision Box overlays."""

from __future__ import annotations

from dataclasses import dataclass, field

import pygame

from super_mario_jev.config import (
    GAME_VIEW_HEIGHT,
    GAME_VIEW_WIDTH,
    GROUND_ROW,
    HUD_PANEL_WIDTH,
    TILE_SIZE,
    TOP_BAR_HEIGHT,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from super_mario_jev.game.engine import GameEngine, GameStatus
from super_mario_jev.game.level1 import TileType
from super_mario_jev.game.sprites import (
    CASTLE_DARK,
    CASTLE_DOOR,
    CASTLE_STONE,
    CLOUD_SHADOW,
    CLOUD_WHITE,
    FLAG_GREEN,
    FLAG_ORB,
    FLAG_POLE,
    HILL_DARK,
    HILL_LIGHT,
    SKY_COLOR,
    SpriteBank,
)
from super_mario_jev.jev.schema import Box


@dataclass(slots=True)
class HudTelemetry:
    backend_name: str = "local-neural"
    model_name: str = "system-one-mlp-v1"
    perception_mode: str = "structured"  # structured | vision
    auto_play: bool = True
    chosen_action: str = "RUN_RIGHT"
    action_probs: dict[str, float] = field(default_factory=dict)
    choice_confidence: float = 0.0
    must_jump_noul: float = 0.0
    danger_score: float = 0.0
    danger_label: str = "SAFE"
    latency_ms: float = 0.0
    total_calls: int = 0
    fps: float = 60.0
    state_summary: str = ""
    vision_boxes: list[tuple[str, Box, tuple[int, int, int]]] = field(default_factory=list)
    show_vision_boxes: bool = True
    paused: bool = False
    status_note: str = ""


class GameRenderer:
    """Renders the clean-room Level 1-1 canvas + right-hand Jev System One dashboard."""

    def __init__(self) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        self.sprites = SpriteBank()
        self.game_surface = pygame.Surface((GAME_VIEW_WIDTH, GAME_VIEW_HEIGHT))
        self.font_title = pygame.font.SysFont("Menlo,Consolas,DejaVu Sans Mono,monospace", 16, bold=True)
        self.font_med = pygame.font.SysFont("Menlo,Consolas,DejaVu Sans Mono,monospace", 13, bold=True)
        self.font_sm = pygame.font.SysFont("Menlo,Consolas,DejaVu Sans Mono,monospace", 11)
        self.font_xs = pygame.font.SysFont("Menlo,Consolas,DejaVu Sans Mono,monospace", 10)
        self.font_banner = pygame.font.SysFont("Menlo,Consolas,DejaVu Sans Mono,monospace", 28, bold=True)

    def render_game_only(self, engine: GameEngine) -> pygame.Surface:
        """Renders ONLY the clean RGB game framebuffer (used as pure input for Vision Mode!)."""
        surf = self.game_surface
        surf.fill(SKY_COLOR)
        cam_x = engine.camera_x

        self._draw_parallax_bg(surf, cam_x)
        self._draw_tiles(surf, engine, cam_x)
        self._draw_flagpole_and_castle(surf, engine, cam_x)
        self._draw_coins(surf, engine, cam_x)
        self._draw_powerups(surf, engine, cam_x)
        self._draw_enemies(surf, engine, cam_x)
        self._draw_player(surf, engine, cam_x)
        return surf

    def render_frame(self, target: pygame.Surface, engine: GameEngine, hud: HudTelemetry) -> None:
        """Composes full desktop frame: top arcade bar + game canvas (+ boxes) + Jev HUD panel."""
        # 1. Clean game render
        game_surf = self.render_game_only(engine)

        # 2. Composite onto target surface
        target.fill((16, 20, 30))
        self._draw_top_bar(target, engine, hud)
        target.blit(game_surf, (0, TOP_BAR_HEIGHT))

        # 3. Draw pop effects & optional Vision Mode Jev Boxes over the viewport copy
        self._draw_effects(target, engine, engine.camera_x)
        if hud.show_vision_boxes and hud.vision_boxes:
            self._draw_vision_boxes(target, hud.vision_boxes)

        # 4. Victory / Game Over / Pause Banner
        if engine.status == GameStatus.WON:
            self._draw_overlay_banner(target, "LEVEL 1-1 CLEAR!", f"SCORE {engine.score}  |  PRESS [R] TO REPLAY", (48, 224, 128))
        elif engine.status == GameStatus.GAME_OVER:
            self._draw_overlay_banner(target, "TRY AGAIN", f"CAUSE: {engine.death_reason}  |  PRESS [R] TO RESTART", (245, 96, 96))
        elif hud.paused:
            self._draw_overlay_banner(target, "PAUSED", "PRESS [P] TO RESUME", (248, 212, 72))

        # 5. Right-side Jev System One Dashboard
        self._draw_hud_panel(target, engine, hud)

    def _draw_parallax_bg(self, surf: pygame.Surface, cam_x: float) -> None:
        # Soft hills (0.35x parallax) — clipped cleanly above ground line so pits show pure sky
        base_y = GROUND_ROW * TILE_SIZE
        old_clip = surf.get_clip()
        surf.set_clip(pygame.Rect(0, 0, GAME_VIEW_WIDTH, base_y))
        for i in range(-1, 14):
            hx = int(i * 220 - (cam_x * 0.35) % 220)
            w = 150 if i % 2 == 0 else 105
            h = 68 if i % 2 == 0 else 44
            pygame.draw.ellipse(surf, HILL_LIGHT, (hx, base_y - h, w, h * 2))
            pygame.draw.arc(surf, HILL_DARK, (hx, base_y - h, w, h * 2), 0.1, 3.04, 2)
        surf.set_clip(old_clip)

        # Fluffy clouds (0.2x parallax)
        for i in range(-1, 10):
            cx = int(i * 250 + 40 - (cam_x * 0.20) % 250)
            cy = 48 + (i % 3) * 34
            pygame.draw.ellipse(surf, CLOUD_SHADOW, (cx, cy + 12, 74, 22))
            pygame.draw.ellipse(surf, CLOUD_WHITE, (cx + 2, cy + 8, 70, 22))
            pygame.draw.circle(surf, CLOUD_WHITE, (cx + 24, cy + 12), 14)
            pygame.draw.circle(surf, CLOUD_WHITE, (cx + 44, cy + 9), 17)

    def _draw_tiles(self, surf: pygame.Surface, engine: GameEngine, cam_x: float) -> None:
        start_col = max(0, int(cam_x // TILE_SIZE) - 1)
        end_col = min(engine.level.width_tiles, start_col + (GAME_VIEW_WIDTH // TILE_SIZE) + 3)
        q_idx = (engine.frame_count // 12) % len(self.sprites.qblock_frames)

        for row in range(engine.level.height_tiles):
            y = row * TILE_SIZE
            for col in range(start_col, end_col):
                t = engine.level.tiles[row][col]
                if t == TileType.EMPTY:
                    continue
                x = int(col * TILE_SIZE - cam_x)
                if t == TileType.GROUND:
                    surf.blit(self.sprites.ground, (x, y))
                elif t == TileType.BRICK:
                    surf.blit(self.sprites.brick, (x, y))
                elif t in (TileType.QUESTION_COIN, TileType.QUESTION_MUSHROOM):
                    surf.blit(self.sprites.qblock_frames[q_idx], (x, y))
                elif t == TileType.USED_BLOCK:
                    surf.blit(self.sprites.used_block, (x, y))
                elif t == TileType.STAIR:
                    surf.blit(self.sprites.stair, (x, y))
                elif t == TileType.PIPE_TOP_LEFT:
                    surf.blit(self.sprites.pipe_tl, (x, y))
                elif t == TileType.PIPE_TOP_RIGHT:
                    surf.blit(self.sprites.pipe_tr, (x, y))
                elif t == TileType.PIPE_BODY_LEFT:
                    surf.blit(self.sprites.pipe_bl, (x, y))
                elif t == TileType.PIPE_BODY_RIGHT:
                    surf.blit(self.sprites.pipe_br, (x, y))

    def _draw_flagpole_and_castle(self, surf: pygame.Surface, engine: GameEngine, cam_x: float) -> None:
        px = int(engine.level.flagpole_x - cam_x)
        top_y = (GROUND_ROW - 9) * TILE_SIZE
        bot_y = (GROUND_ROW - 1) * TILE_SIZE
        if -40 <= px <= GAME_VIEW_WIDTH + 40:
            pygame.draw.rect(surf, (130, 140, 156), (px - 2, top_y, 6, bot_y - top_y))
            pygame.draw.rect(surf, FLAG_POLE, (px - 1, top_y, 4, bot_y - top_y))
            pygame.draw.circle(surf, FLAG_ORB, (px + 1, top_y), 8)
            fy = int(engine.flag_y)
            pygame.draw.polygon(surf, FLAG_GREEN, [(px + 2, fy), (px + 32, fy + 10), (px + 2, fy + 22)])
            pygame.draw.polygon(surf, (20, 130, 62), [(px + 2, fy), (px + 32, fy + 10), (px + 2, fy + 22)], 2)

        # Clean pixel castle behind flagpole
        cx = int(engine.level.castle_col * TILE_SIZE - cam_x)
        base_y = GROUND_ROW * TILE_SIZE
        if -180 <= cx <= GAME_VIEW_WIDTH + 40:
            # Main keep
            pygame.draw.rect(surf, CASTLE_STONE, (cx, base_y - 112, 128, 112))
            pygame.draw.rect(surf, CASTLE_DARK, (cx, base_y - 112, 128, 112), 2)
            # Upper tower
            pygame.draw.rect(surf, CASTLE_STONE, (cx + 24, base_y - 154, 80, 44))
            pygame.draw.rect(surf, CASTLE_DARK, (cx + 24, base_y - 154, 80, 44), 2)
            # Battlements
            for i in range(5):
                pygame.draw.rect(surf, CASTLE_STONE, (cx + 4 + i * 26, base_y - 124, 16, 12))
                pygame.draw.rect(surf, CASTLE_DARK, (cx + 4 + i * 26, base_y - 124, 16, 12), 2)
            for i in range(3):
                pygame.draw.rect(surf, CASTLE_STONE, (cx + 28 + i * 28, base_y - 166, 16, 12))
                pygame.draw.rect(surf, CASTLE_DARK, (cx + 28 + i * 28, base_y - 166, 16, 12), 2)
            # Arched doorway + windows
            pygame.draw.rect(surf, CASTLE_DOOR, (cx + 48, base_y - 52, 32, 52))
            pygame.draw.circle(surf, CASTLE_DOOR, (cx + 64, base_y - 52), 16)
            pygame.draw.rect(surf, CASTLE_DOOR, (cx + 38, base_y - 140, 14, 18))
            pygame.draw.rect(surf, CASTLE_DOOR, (cx + 76, base_y - 140, 14, 18))

    def _draw_coins(self, surf: pygame.Surface, engine: GameEngine, cam_x: float) -> None:
        frame = (engine.frame_count // 8) % len(self.sprites.coin_frames)
        sprite = self.sprites.coin_frames[frame]
        for coin in engine.coins:
            if coin.collected:
                continue
            sx = int(coin.x - cam_x)
            if -32 <= sx <= GAME_VIEW_WIDTH + 32:
                surf.blit(sprite, (sx, int(coin.y)))

    def _draw_powerups(self, surf: pygame.Surface, engine: GameEngine, cam_x: float) -> None:
        for item in engine.powerups:
            if item.collected:
                continue
            sx = int(item.x - cam_x)
            if -32 <= sx <= GAME_VIEW_WIDTH + 32:
                surf.blit(self.sprites.mushroom, (sx - 2, int(item.y)))

    def _draw_enemies(self, surf: pygame.Surface, engine: GameEngine, cam_x: float) -> None:
        for e in engine.enemies:
            sx = int(e.x - cam_x)
            if sx < -48 or sx > GAME_VIEW_WIDTH + 48:
                continue
            if not e.alive:
                if e.squashed_timer > 0.0:
                    surf.blit(self.sprites.walker_squashed, (sx, int(e.y + 14)))
                continue

            step = int(e.anim_timer) % 2
            if e.kind == "walker":
                surf.blit(self.sprites.walker_frames[step], (sx - 1, int(e.y)))
            else:
                if e.shell_state == "walking":
                    spr = self.sprites.shell_walk_r[step] if e.vx > 0 else self.sprites.shell_walk_l[step]
                    surf.blit(spr, (sx - 1, int(e.y)))
                else:
                    surf.blit(self.sprites.shell_tucked, (sx + 1, int(e.y + 2)))

    def _draw_player(self, surf: pygame.Surface, engine: GameEngine, cam_x: float) -> None:
        p = engine.player
        if not p.alive:
            return
        if p.invincible_timer > 0.0 and (engine.frame_count // 3) % 2 == 0:
            return
        sx = int(p.x - cam_x)
        sy = int(p.y)
        step = int(p.anim_timer) % 2
        if p.big:
            if not p.on_ground:
                spr = self.sprites.hero_big_jump_r if p.facing_right else self.sprites.hero_big_jump_l
            else:
                spr = self.sprites.hero_big_right[step] if p.facing_right else self.sprites.hero_big_left[step]
            surf.blit(spr, (sx - 1, sy - 4))
        else:
            if not p.on_ground:
                spr = self.sprites.hero_small_jump_r if p.facing_right else self.sprites.hero_small_jump_l
            else:
                spr = self.sprites.hero_small_right[step] if p.facing_right else self.sprites.hero_small_left[step]
            surf.blit(spr, (sx - 1, sy + 2))

    def _draw_effects(self, target: pygame.Surface, engine: GameEngine, cam_x: float) -> None:
        for eff in engine.effects:
            sx = int(eff.x - cam_x)
            sy = int(eff.y) + TOP_BAR_HEIGHT
            if 0 <= sx <= GAME_VIEW_WIDTH - 40:
                txt = self.font_sm.render(eff.text, True, eff.color)
                target.blit(txt, (sx, sy))

    def _draw_vision_boxes(
        self,
        target: pygame.Surface,
        boxes: list[tuple[str, Box, tuple[int, int, int]]],
    ) -> None:
        for label, box, color in boxes:
            x1 = int(box.left * GAME_VIEW_WIDTH)
            y1 = int(box.top * GAME_VIEW_HEIGHT) + TOP_BAR_HEIGHT
            x2 = int(box.right * GAME_VIEW_WIDTH)
            y2 = int(box.bottom * GAME_VIEW_HEIGHT) + TOP_BAR_HEIGHT
            w = max(4, x2 - x1)
            h = max(4, y2 - y1)
            pygame.draw.rect(target, color, (x1, y1, w, h), 2)
            tag = self.font_xs.render(label, True, (12, 16, 24))
            bg_rect = pygame.Rect(x1, max(TOP_BAR_HEIGHT, y1 - 14), tag.get_width() + 6, 13)
            pygame.draw.rect(target, color, bg_rect)
            target.blit(tag, (bg_rect.x + 3, bg_rect.y + 1))

    def _draw_top_bar(self, target: pygame.Surface, engine: GameEngine, hud: HudTelemetry) -> None:
        pygame.draw.rect(target, (20, 25, 38), (0, 0, WINDOW_WIDTH, TOP_BAR_HEIGHT))
        pygame.draw.line(target, (48, 60, 88), (0, TOP_BAR_HEIGHT - 1), (WINDOW_WIDTH, TOP_BAR_HEIGHT - 1), 1)

        items = [
            f"WORLD 1-1",
            f"SCORE {engine.score:06d}",
            f"COINS {engine.coin_count:02d}",
            f"TIME {int(engine.time_remaining):03d}",
            f"PROG {engine.progress * 100:5.1f}%",
            f"FPS {hud.fps:4.1f}",
        ]
        x = 14
        for idx, text in enumerate(items):
            col = (255, 224, 92) if idx in (0, 2) else (228, 236, 248)
            surf = self.font_med.render(text, True, col)
            target.blit(surf, (x, 14))
            x += surf.get_width() + 22

        # Progress bar in top bar right side
        bar_x = GAME_VIEW_WIDTH + 14
        bar_w = HUD_PANEL_WIDTH - 28
        pygame.draw.rect(target, (36, 44, 66), (bar_x, 15, bar_w, 14), border_radius=4)
        fill_w = int(bar_w * engine.progress)
        if fill_w > 0:
            pygame.draw.rect(target, (56, 214, 132), (bar_x, 15, fill_w, 14), border_radius=4)
        lbl = self.font_xs.render("LEVEL 1 PROGRESS", True, (240, 244, 255))
        target.blit(lbl, (bar_x + (bar_w - lbl.get_width()) // 2, 16))

    def _draw_hud_panel(self, target: pygame.Surface, engine: GameEngine, hud: HudTelemetry) -> None:
        px = GAME_VIEW_WIDTH
        py = TOP_BAR_HEIGHT
        pygame.draw.rect(target, (22, 27, 40), (px, py, HUD_PANEL_WIDTH, GAME_VIEW_HEIGHT))
        pygame.draw.line(target, (52, 66, 98), (px, py), (px, WINDOW_HEIGHT), 2)

        y = py + 12
        x = px + 14
        inner_w = HUD_PANEL_WIDTH - 28

        # Header
        title = self.font_title.render("JEV SYSTEM ONE HUD", True, (116, 214, 255))
        target.blit(title, (x, y))
        y += 24

        # Badges: AUTO/MANUAL + MODE
        ctrl_txt = "AUTO AGENT" if hud.auto_play else "MANUAL PLAY"
        ctrl_col = (44, 196, 122) if hud.auto_play else (240, 168, 52)
        self._draw_pill(target, x, y, ctrl_txt, ctrl_col)

        mode_txt = "VISION [BOX]" if hud.perception_mode == "vision" else "STRUCTURED"
        mode_col = (168, 108, 252) if hud.perception_mode == "vision" else (62, 156, 248)
        self._draw_pill(target, x + 116, y, mode_txt, mode_col)
        y += 28

        # Backend info card
        pygame.draw.rect(target, (30, 38, 56), (x, y, inner_w, 56), border_radius=6)
        b_line = self.font_sm.render(f"Backend : {hud.backend_name}", True, (232, 240, 255))
        m_line = self.font_xs.render(f"Model   : {hud.model_name}", True, (172, 190, 224))
        l_line = self.font_xs.render(
            f"Latency : {hud.latency_ms:5.1f} ms  |  Calls: {hud.total_calls}",
            True,
            (132, 232, 178),
        )
        target.blit(b_line, (x + 8, y + 6))
        target.blit(m_line, (x + 8, y + 23))
        target.blit(l_line, (x + 8, y + 38))
        y += 66

        # 1. Choice Primitive (Action Probability Distribution)
        c_hdr = self.font_sm.render(
            f"CHOICE: action  (conf {hud.choice_confidence * 100:4.1f}%)",
            True,
            (248, 216, 102),
        )
        target.blit(c_hdr, (x, y))
        y += 18

        ordered_actions = ["RUN_RIGHT", "JUMP_SHORT", "JUMP_HIGH", "WAIT_HOLD", "BACK_OFF"]
        for act in ordered_actions:
            prob = hud.action_probs.get(act, 0.0)
            is_top = act == hud.chosen_action
            lbl_col = (120, 255, 168) if is_top else (188, 200, 224)
            lbl = self.font_xs.render(f"{act:<10s} {prob * 100:5.1f}%", True, lbl_col)
            target.blit(lbl, (x, y))
            bar_x = x + 116
            bar_w = inner_w - 116
            pygame.draw.rect(target, (38, 46, 68), (bar_x, y + 2, bar_w, 10), border_radius=3)
            fill = int(bar_w * max(0.0, min(1.0, prob)))
            if fill > 0:
                col = (64, 228, 146) if is_top else (88, 134, 218)
                pygame.draw.rect(target, col, (bar_x, y + 2, fill, 10), border_radius=3)
            y += 18

        y += 8

        # 2. Noul Primitive (must_jump probability 0..1)
        noul_pct = max(0.0, min(1.0, hud.must_jump_noul))
        n_hdr = self.font_sm.render(f"NOUL: must_jump = {noul_pct:.2f}", True, (118, 220, 255))
        target.blit(n_hdr, (x, y))
        y += 17
        pygame.draw.rect(target, (38, 46, 68), (x, y, inner_w, 12), border_radius=4)
        n_col = (255, 128, 86) if noul_pct >= 0.5 else (72, 182, 246)
        pygame.draw.rect(target, n_col, (x, y, int(inner_w * noul_pct), 12), border_radius=4)
        y += 22

        # 3. Score Primitive (danger_level 0..3)
        score_ratio = max(0.0, min(1.0, hud.danger_score / 3.0))
        s_hdr = self.font_sm.render(
            f"SCORE: danger = {hud.danger_score:.2f}/3.0 ({hud.danger_label})",
            True,
            (255, 166, 122),
        )
        target.blit(s_hdr, (x, y))
        y += 17
        pygame.draw.rect(target, (38, 46, 68), (x, y, inner_w, 12), border_radius=4)
        if score_ratio < 0.34:
            scol = (64, 216, 138)
        elif score_ratio < 0.67:
            scol = (248, 202, 66)
        else:
            scol = (246, 86, 86)
        pygame.draw.rect(target, scol, (x, y, int(inner_w * score_ratio), 12), border_radius=4)
        y += 22

        # 4. Compact state summary box
        pygame.draw.rect(target, (28, 34, 50), (x, y, inner_w, 72), border_radius=6)
        st_hdr = self.font_xs.render("PERCEPTION SNAPSHOT:", True, (148, 170, 210))
        target.blit(st_hdr, (x + 8, y + 5))
        lines = _wrap_text(hud.state_summary or "Initializing...", 42)[:3]
        for idx, line in enumerate(lines):
            surf = self.font_xs.render(line, True, (216, 224, 240))
            target.blit(surf, (x + 8, y + 20 + idx * 15))
        y += 80

        # 5. Hotkeys footer
        pygame.draw.line(target, (44, 54, 78), (x, y), (x + inner_w, y), 1)
        y += 8
        hotkeys = [
            "[A] Auto/Manual   [M] Struct/Vision",
            "[B] Switch Model  [V] Vision Boxes",
            "[R] Restart       [P] Pause  [ESC] Quit",
            "Manual: Left/Right + Space + Shift",
        ]
        for hk in hotkeys:
            surf = self.font_xs.render(hk, True, (152, 168, 202))
            target.blit(surf, (x, y))
            y += 14

        if hud.status_note:
            note = self.font_xs.render(hud.status_note[:44], True, (255, 220, 110))
            target.blit(note, (x, WINDOW_HEIGHT - 18))

    def _draw_pill(
        self,
        target: pygame.Surface,
        x: int,
        y: int,
        text: str,
        bg: tuple[int, int, int],
    ) -> None:
        surf = self.font_xs.render(text, True, (14, 18, 26))
        rect = pygame.Rect(x, y, surf.get_width() + 14, 20)
        pygame.draw.rect(target, bg, rect, border_radius=10)
        target.blit(surf, (x + 7, y + 4))

    def _draw_overlay_banner(
        self,
        target: pygame.Surface,
        title: str,
        subtitle: str,
        accent: tuple[int, int, int],
    ) -> None:
        overlay = pygame.Surface((GAME_VIEW_WIDTH, 110), pygame.SRCALPHA)
        overlay.fill((12, 16, 28, 205))
        by = TOP_BAR_HEIGHT + (GAME_VIEW_HEIGHT - 110) // 2
        target.blit(overlay, (0, by))
        pygame.draw.line(target, accent, (0, by), (GAME_VIEW_WIDTH, by), 3)
        pygame.draw.line(target, accent, (0, by + 110), (GAME_VIEW_WIDTH, by + 110), 3)

        t_surf = self.font_banner.render(title, True, accent)
        s_surf = self.font_med.render(subtitle, True, (236, 242, 255))
        target.blit(t_surf, ((GAME_VIEW_WIDTH - t_surf.get_width()) // 2, by + 22))
        target.blit(s_surf, ((GAME_VIEW_WIDTH - s_surf.get_width()) // 2, by + 68))


def _wrap_text(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= width:
            cur = f"{cur} {w}" if cur else w
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines
