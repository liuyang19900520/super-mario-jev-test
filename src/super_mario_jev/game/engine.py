"""Deterministic 60Hz fixed-timestep physics and simulation engine for Level 1-1."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from super_mario_jev.config import (
    AIR_ACCEL,
    DT,
    ENEMY_SPEED,
    FRICTION,
    GAME_VIEW_WIDTH,
    GRAVITY,
    GRAVITY_HOLD_JUMP,
    GROUND_ROW,
    JUMP_VELOCITY,
    LEVEL_TIME_LIMIT,
    MAX_FALL_SPEED,
    MAX_RUN_SPEED,
    MAX_WALK_SPEED,
    RUN_ACCEL,
    SHELL_SPEED,
    STOMP_BOUNCE_VELOCITY,
    TILE_SIZE,
    WALK_ACCEL,
)
from super_mario_jev.game.entities import (
    Enemy,
    FloatingCoin,
    Player,
    PopEffect,
    Powerup,
    rects_overlap,
)
from super_mario_jev.game.level1 import Level1Map, TileType, build_level1_map


class GameStatus(str, Enum):
    PLAYING = "PLAYING"
    FLAG_SLIDE = "FLAG_SLIDE"
    WON = "WON"
    GAME_OVER = "GAME_OVER"


@dataclass(slots=True)
class ActionInput:
    """Low-level controller button state for a single physics frame."""

    left: bool = False
    right: bool = False
    jump: bool = False
    run: bool = False


class GameEngine:
    """Clean, deterministic Level 1-1 physics engine supporting headless & windowed runs."""

    def __init__(self) -> None:
        self.level: Level1Map = build_level1_map()
        self.player: Player = Player(x=0.0, y=0.0)
        self.enemies: list[Enemy] = []
        self.powerups: list[Powerup] = []
        self.coins: list[FloatingCoin] = []
        self.effects: list[PopEffect] = []
        self.camera_x: float = 0.0
        self.score: int = 0
        self.coin_count: int = 0
        self.elapsed_time: float = 0.0
        self.frame_count: int = 0
        self.status: GameStatus = GameStatus.PLAYING
        self.death_reason: str = ""
        self.flag_y: float = 0.0
        self.enemies_stomped: int = 0
        self._jump_was_pressed: bool = False
        self.reset()

    def reset(self) -> None:
        self.level = build_level1_map()
        spawn_x = self.level.spawn_col * TILE_SIZE
        spawn_y = GROUND_ROW * TILE_SIZE - 28.0
        self.player = Player(x=spawn_x, y=spawn_y, on_ground=True)
        self.enemies = [
            Enemy(
                kind=sp.kind,
                x=sp.col * TILE_SIZE + 3.0,
                y=sp.row * TILE_SIZE + (TILE_SIZE - 24.0),
                vx=-ENEMY_SPEED,
            )
            for sp in self.level.enemy_spawns
        ]
        self.powerups = []
        self.coins = [
            FloatingCoin(
                x=cs.col * TILE_SIZE + 6.0,
                y=cs.row * TILE_SIZE + 4.0,
            )
            for cs in self.level.coin_spawns
        ]
        self.effects = []
        self.camera_x = 0.0
        self.score = 0
        self.coin_count = 0
        self.elapsed_time = 0.0
        self.frame_count = 0
        self.status = GameStatus.PLAYING
        self.death_reason = ""
        self.flag_y = (GROUND_ROW - 9) * TILE_SIZE + 10.0
        self.enemies_stomped = 0
        self._jump_was_pressed = False

    @property
    def progress(self) -> float:
        start = self.level.spawn_col * TILE_SIZE
        end = self.level.flagpole_x
        if end <= start:
            return 1.0
        return max(0.0, min(1.0, (self.player.x - start) / (end - start)))

    @property
    def time_remaining(self) -> float:
        return max(0.0, LEVEL_TIME_LIMIT - self.elapsed_time)

    def step(self, action: ActionInput, dt: float = DT) -> None:
        self.frame_count += 1

        if self.status == GameStatus.WON or self.status == GameStatus.GAME_OVER:
            self._update_effects(dt)
            return

        if self.status == GameStatus.FLAG_SLIDE:
            self._step_flag_slide(dt)
            self._update_effects(dt)
            return

        self.elapsed_time += dt
        if self.elapsed_time >= LEVEL_TIME_LIMIT:
            self._kill_player("timeout")
            return

        self._step_player(action, dt)
        self._step_powerups(dt)
        self._step_enemies(dt)
        self._check_coins()
        self._check_flagpole()
        self._update_camera()
        self._update_effects(dt)

    def _step_player(self, action: ActionInput, dt: float) -> None:
        p = self.player
        if p.invincible_timer > 0.0:
            p.invincible_timer = max(0.0, p.invincible_timer - dt)

        # Horizontal movement
        max_spd = MAX_RUN_SPEED if action.run else MAX_WALK_SPEED
        accel = (RUN_ACCEL if action.run else WALK_ACCEL) if p.on_ground else AIR_ACCEL

        if action.right and not action.left:
            p.vx = min(max_spd, p.vx + accel * dt)
            p.facing_right = True
        elif action.left and not action.right:
            p.vx = max(-max_spd, p.vx - accel * dt)
            p.facing_right = False
        elif p.on_ground:
            if abs(p.vx) <= FRICTION * dt:
                p.vx = 0.0
            else:
                p.vx -= FRICTION * dt * (1.0 if p.vx > 0 else -1.0)
        else:
            # Gentle air drag
            p.vx *= 0.985

        # Coyote time helps both humans & AI execute crisp ledge jumps
        if p.on_ground:
            p.coyote_timer = 0.08
        else:
            p.coyote_timer = max(0.0, p.coyote_timer - dt)

        # Jump trigger (rising edge OR grounded continuous hold if just landed)
        jump_edge = action.jump and not self._jump_was_pressed
        if (jump_edge or (action.jump and p.on_ground)) and (p.on_ground or p.coyote_timer > 0.0):
            p.vy = JUMP_VELOCITY
            p.on_ground = False
            p.coyote_timer = 0.0
            p.jump_held = True

        if not action.jump:
            p.jump_held = False
        self._jump_was_pressed = action.jump

        # Variable jump gravity
        grav = GRAVITY_HOLD_JUMP if (p.jump_held and p.vy < 0.0) else GRAVITY
        p.vy = min(MAX_FALL_SPEED, p.vy + grav * dt)

        # Resolve X axis
        p.x += p.vx * dt
        if p.x < self.camera_x:
            p.x = self.camera_x
            if p.vx < 0:
                p.vx = 0.0
        self._resolve_player_x()

        # Resolve Y axis
        p.y += p.vy * dt
        p.on_ground = False
        self._resolve_player_y()

        # Animation timer
        if abs(p.vx) > 15.0 and p.on_ground:
            p.anim_timer += dt * (abs(p.vx) / 36.0)
        else:
            p.anim_timer = 0.0

        # Pit death check
        if p.y > self.level.pixel_height + 24.0:
            self._kill_player("fell_in_pit")

    def _resolve_player_x(self) -> None:
        p = self.player
        top_row = max(0, int((p.y + 2.0) // TILE_SIZE))
        bot_row = min(self.level.height_tiles - 1, int((p.bottom - 2.0) // TILE_SIZE))

        if p.vx > 0.0:
            col = int((p.right - 0.5) // TILE_SIZE)
            for row in range(top_row, bot_row + 1):
                if self.level.is_solid(col, row):
                    p.x = col * TILE_SIZE - p.width
                    p.vx = 0.0
                    return
        elif p.vx < 0.0:
            col = int(p.x // TILE_SIZE)
            for row in range(top_row, bot_row + 1):
                if self.level.is_solid(col, row):
                    p.x = (col + 1) * TILE_SIZE
                    p.vx = 0.0
                    return

    def _resolve_player_y(self) -> None:
        p = self.player
        left_col = max(0, int((p.x + 3.0) // TILE_SIZE))
        right_col = min(self.level.width_tiles - 1, int((p.right - 3.0) // TILE_SIZE))

        if p.vy >= 0.0:
            row = int(p.bottom // TILE_SIZE)
            if 0 <= row < self.level.height_tiles:
                for col in range(left_col, right_col + 1):
                    if self.level.is_solid(col, row):
                        p.y = row * TILE_SIZE - p.height
                        p.vy = 0.0
                        p.on_ground = True
                        return
        elif p.vy < 0.0:
            row = int(p.y // TILE_SIZE)
            if 0 <= row < self.level.height_tiles:
                hit_cols = [col for col in range(left_col, right_col + 1) if self.level.is_solid(col, row)]
                if hit_cols:
                    p.y = (row + 1) * TILE_SIZE
                    p.vy = 20.0
                    p.jump_held = False
                    # Choose the block closest to player's horizontal center
                    center_col = min(hit_cols, key=lambda c: abs((c + 0.5) * TILE_SIZE - p.center_x))
                    self._bump_block(center_col, row)

    def _bump_block(self, col: int, row: int) -> None:
        tile = self.level.get_tile(col, row)
        bx = col * TILE_SIZE + 8.0
        by = row * TILE_SIZE - 8.0

        if tile == TileType.QUESTION_COIN:
            self.level.set_tile(col, row, TileType.USED_BLOCK)
            self.coin_count += 1
            self.score += 200
            self.effects.append(PopEffect(bx, by, -75.0, "+200", (255, 224, 72)))
        elif tile == TileType.QUESTION_MUSHROOM:
            self.level.set_tile(col, row, TileType.USED_BLOCK)
            self.score += 100
            self.powerups.append(
                Powerup(
                    x=col * TILE_SIZE + 4.0,
                    y=row * TILE_SIZE - 2.0,
                    emerge_target_y=(row - 1) * TILE_SIZE + (TILE_SIZE - 22.0),
                    emerging=True,
                )
            )
            self.effects.append(PopEffect(bx, by, -60.0, "POWER!", (255, 160, 48)))
        elif tile == TileType.BRICK and self.player.big:
            self.level.set_tile(col, row, TileType.EMPTY)
            self.score += 50
            self.effects.append(PopEffect(bx, by, -65.0, "+50", (236, 152, 92)))

    def _step_powerups(self, dt: float) -> None:
        p = self.player
        for item in self.powerups:
            if item.collected:
                continue
            if item.emerging:
                item.y -= 48.0 * dt
                if item.y <= item.emerge_target_y:
                    item.y = item.emerge_target_y
                    item.emerging = False
            else:
                item.vy = min(MAX_FALL_SPEED, item.vy + GRAVITY * dt)
                item.x += item.vx * dt
                # Wall bounce
                c_check = int((item.right if item.vx > 0 else item.x) // TILE_SIZE)
                r_mid = int((item.y + item.height * 0.5) // TILE_SIZE)
                if self.level.is_solid(c_check, r_mid):
                    item.vx = -item.vx
                    item.x += item.vx * dt

                item.y += item.vy * dt
                r_bot = int(item.bottom // TILE_SIZE)
                c_left = int((item.x + 2) // TILE_SIZE)
                c_right = int((item.right - 2) // TILE_SIZE)
                if 0 <= r_bot < self.level.height_tiles:
                    if self.level.is_solid(c_left, r_bot) or self.level.is_solid(c_right, r_bot):
                        item.y = r_bot * TILE_SIZE - item.height
                        item.vy = 0.0
                if item.y > self.level.pixel_height + 40:
                    item.collected = True
                    continue

            if rects_overlap(p.x, p.y, p.width, p.height, item.x, item.y, item.width, item.height):
                item.collected = True
                self.score += 1000
                if not p.big:
                    old_bottom = p.bottom
                    p.big = True
                    p.y = old_bottom - p.height
                self.effects.append(PopEffect(p.x, p.y - 12, -55.0, "+1000", (110, 255, 130)))

    def _step_enemies(self, dt: float) -> None:
        p = self.player
        activate_horizon = self.camera_x + GAME_VIEW_WIDTH + 96.0

        for e in self.enemies:
            if not e.alive:
                if e.squashed_timer > 0.0:
                    e.squashed_timer = max(0.0, e.squashed_timer - dt)
                continue

            if not e.active:
                if e.x <= activate_horizon:
                    e.active = True
                else:
                    continue

            e.anim_timer += dt * 6.0
            e.vy = min(MAX_FALL_SPEED, e.vy + GRAVITY * dt)

            # Horizontal step + wall bounce
            e.x += e.vx * dt
            if e.vx != 0.0:
                check_col = int((e.right if e.vx > 0 else e.x) // TILE_SIZE)
                top_r = max(0, int((e.y + 3) // TILE_SIZE))
                bot_r = min(self.level.height_tiles - 1, int((e.bottom - 3) // TILE_SIZE))
                hit_wall = any(self.level.is_solid(check_col, r) for r in range(top_r, bot_r + 1))
                if hit_wall:
                    if e.vx > 0:
                        e.x = check_col * TILE_SIZE - e.width
                    else:
                        e.x = (check_col + 1) * TILE_SIZE
                    e.vx = -e.vx

            # Vertical step
            e.y += e.vy * dt
            bot_r = int(e.bottom // TILE_SIZE)
            c_left = max(0, int((e.x + 2) // TILE_SIZE))
            c_right = min(self.level.width_tiles - 1, int((e.right - 2) // TILE_SIZE))
            if 0 <= bot_r < self.level.height_tiles:
                if self.level.is_solid(c_left, bot_r) or self.level.is_solid(c_right, bot_r):
                    e.y = bot_r * TILE_SIZE - e.height
                    e.vy = 0.0

            if e.y > self.level.pixel_height + 40 or e.x < self.camera_x - 160:
                e.alive = False
                continue

            # Sliding shell takes out other enemies
            if e.kind == "shell" and e.shell_state == "sliding":
                for other in self.enemies:
                    if other is e or not other.alive:
                        continue
                    if rects_overlap(e.x, e.y, e.width, e.height, other.x, other.y, other.width, other.height):
                        other.alive = False
                        other.squashed_timer = 0.35
                        self.score += 200
                        self.enemies_stomped += 1
                        self.effects.append(PopEffect(other.x, other.y - 10, -60.0, "+200", (120, 236, 255)))

            # Player <-> Enemy interaction
            if not rects_overlap(p.x, p.y, p.width, p.height, e.x, e.y, e.width, e.height):
                continue

            # Generous classic arcade stomp condition
            stomp = p.vy > 0.0 and (p.bottom - p.vy * dt) <= (e.y + e.height * 0.58)
            if stomp:
                p.y = e.y - p.height
                p.vy = STOMP_BOUNCE_VELOCITY
                p.on_ground = False
                self.enemies_stomped += 1
                if e.kind == "walker":
                    e.alive = False
                    e.squashed_timer = 0.4
                    self.score += 100
                    self.effects.append(PopEffect(e.x, e.y - 10, -65.0, "+100", (255, 255, 255)))
                else:
                    if e.shell_state == "walking":
                        e.shell_state = "tucked"
                        e.vx = 0.0
                        e.height = 18.0
                        e.y += 6.0
                        self.score += 100
                        self.effects.append(PopEffect(e.x, e.y - 10, -65.0, "SHELL!", (90, 240, 255)))
                    elif e.shell_state == "tucked":
                        e.shell_state = "sliding"
                        e.vx = SHELL_SPEED if p.center_x <= e.center_x else -SHELL_SPEED
                        self.score += 150
                    else:
                        e.shell_state = "tucked"
                        e.vx = 0.0
            elif e.kind == "shell" and e.shell_state == "tucked":
                # Kick stationary shell safely
                e.shell_state = "sliding"
                e.vx = SHELL_SPEED if p.center_x <= e.center_x else -SHELL_SPEED
                e.x += (12.0 if e.vx > 0 else -12.0)
                self.score += 100
            elif p.invincible_timer <= 0.0:
                if p.big:
                    old_bottom = p.bottom
                    p.big = False
                    p.y = old_bottom - p.height
                    p.invincible_timer = 1.6
                    self.effects.append(PopEffect(p.x, p.y - 10, -50.0, "SHIELD!", (255, 190, 80)))
                else:
                    self._kill_player(f"hit_by_{e.kind}")
                    return

    def _check_coins(self) -> None:
        p = self.player
        for coin in self.coins:
            if coin.collected:
                continue
            if rects_overlap(p.x, p.y, p.width, p.height, coin.x, coin.y, coin.size, coin.size):
                coin.collected = True
                self.coin_count += 1
                self.score += 100
                self.effects.append(PopEffect(coin.x, coin.y - 8, -60.0, "+100", (255, 224, 60)))

    def _check_flagpole(self) -> None:
        p = self.player
        pole_x = self.level.flagpole_x
        if p.right >= pole_x - 4.0:
            self.status = GameStatus.FLAG_SLIDE
            p.x = pole_x - p.width * 0.5
            p.vx = 0.0
            p.vy = 0.0
            height_ratio = max(0.0, min(1.0, ((GROUND_ROW - 1) * TILE_SIZE - p.bottom) / (8 * TILE_SIZE)))
            bonus = int(500 + height_ratio * 4500)
            self.score += bonus
            self.effects.append(PopEffect(pole_x - 24, p.y - 14, -45.0, f"+{bonus} CLEAR!", (120, 255, 140), 1.4))

    def _step_flag_slide(self, dt: float) -> None:
        p = self.player
        target_y = (GROUND_ROW - 1) * TILE_SIZE - p.height
        flag_bottom = (GROUND_ROW - 2) * TILE_SIZE
        if self.flag_y < flag_bottom:
            self.flag_y = min(flag_bottom, self.flag_y + 220.0 * dt)
        if p.y < target_y:
            p.y = min(target_y, p.y + 200.0 * dt)
        else:
            # Walk proudly into castle door
            castle_door_x = (self.level.castle_col + 1.5) * TILE_SIZE
            p.facing_right = True
            p.anim_timer += dt * 8.0
            p.y = GROUND_ROW * TILE_SIZE - p.height
            p.x += 120.0 * dt
            self._update_camera()
            if p.x >= castle_door_x:
                self.status = GameStatus.WON

    def _update_camera(self) -> None:
        desired = self.player.x - GAME_VIEW_WIDTH * 0.34
        max_cam = self.level.pixel_width - GAME_VIEW_WIDTH
        if desired > self.camera_x:
            self.camera_x = min(float(max_cam), desired)

    def _update_effects(self, dt: float) -> None:
        alive: list[PopEffect] = []
        for eff in self.effects:
            eff.y += eff.vy * dt
            eff.timer -= dt
            if eff.timer > 0.0:
                alive.append(eff)
        self.effects = alive

    def _kill_player(self, reason: str) -> None:
        self.player.alive = False
        self.status = GameStatus.GAME_OVER
        self.death_reason = reason
