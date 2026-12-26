"""Structured perception extractor producing compact Jev state + 14 normalized features."""

from __future__ import annotations

from dataclasses import dataclass, field

from super_mario_jev.config import GAME_VIEW_HEIGHT, GAME_VIEW_WIDTH, GROUND_ROW, MAX_FALL_SPEED, MAX_RUN_SPEED, TILE_SIZE
from super_mario_jev.game.engine import GameEngine
from super_mario_jev.jev.schema import Box


@dataclass
class PerceptionSnapshot:
    """Unified output of BOTH Structured and Vision perception pipelines."""

    mode: str  # "structured" | "vision"
    features: list[float]  # 14 normalized floats shared across all local System One backends
    state_text: str        # Compact semantic text for Ollama `/v1/systemone`
    cache_key: str         # Quantized tactical bucket key for fast System One caching
    summary: str           # Human-readable HUD summary
    detected_boxes: dict[str, Box] = field(default_factory=dict)
    overlay_boxes: list[tuple[str, Box, tuple[int, int, int]]] = field(default_factory=list)


def _world_rect_to_box(x: float, y: float, w: float, h: float, cam_x: float) -> Box | None:
    sx1 = x - cam_x
    sx2 = sx1 + w
    if sx2 < 0 or sx1 > GAME_VIEW_WIDTH:
        return None
    return Box(
        top=max(0.0, min(1.0, y / GAME_VIEW_HEIGHT)),
        bottom=max(0.0, min(1.0, (y + h) / GAME_VIEW_HEIGHT)),
        left=max(0.0, min(1.0, sx1 / GAME_VIEW_WIDTH)),
        right=max(0.0, min(1.0, sx2 / GAME_VIEW_WIDTH)),
    )


def build_semantic_state(
    mode: str,
    on_ground: bool,
    vx_norm: float,
    vy_norm: float,
    obs_dist_tiles: float,
    obs_h_tiles: float,
    pit_dist_tiles: float,
    pit_w_tiles: float,
    enemy_dist_tiles: float,
    enemy_dy_norm: float,
    enemy_approach: float,
    stuck_wall: bool,
    overhead_low: bool,
    flag_dist_tiles: float,
    is_big: bool,
) -> tuple[str, str, str]:
    """Produces (state_text_for_systemone, cache_key, hud_summary) from perception signals."""
    obs_tag = "NONE"
    if obs_h_tiles >= 2.2 and obs_dist_tiles < 2.8:
        obs_tag = "TALL_WALL_IMMEDIATE"
    elif obs_h_tiles >= 0.5 and obs_dist_tiles < 2.2:
        obs_tag = "LOW_STEP_IMMEDIATE"
    elif obs_h_tiles >= 0.5 and obs_dist_tiles < 4.5:
        obs_tag = "OBSTACLE_APPROACHING"

    pit_tag = "NONE"
    if pit_dist_tiles < 2.2:
        pit_tag = "PIT_EDGE_IMMEDIATE"
    elif pit_dist_tiles < 4.0:
        pit_tag = "PIT_APPROACHING"

    enemy_same_band = -0.65 < enemy_dy_norm < 0.75
    enemy_tag = "NONE"
    if enemy_same_band and enemy_dist_tiles < 2.6:
        enemy_tag = "ENEMY_IMMEDIATE"
    elif enemy_same_band and enemy_dist_tiles < 4.8:
        enemy_tag = "ENEMY_APPROACHING"

    posture = "GROUNDED" if on_ground else ("AIR_UP" if vy_norm < 0 else "AIR_DOWN")
    stuck_tag = "STUCK_AT_WALL" if stuck_wall else "MOVING"
    flag_tag = "FLAG_CLOSE" if flag_dist_tiles < 2.5 else "FAR"

    cache_key = f"{mode}|{posture}|{stuck_tag}|{pit_tag}|{obs_tag}|{enemy_tag}|{flag_tag}"

    parts = [f"SOURCE={mode.upper()}", f"POSTURE={posture}"]
    if stuck_wall and on_ground and obs_h_tiles >= 2.2:
        parts.append("BLOCKED_AGAINST_TALL_WALL (vx=0, need step left run-up)")
    elif pit_tag == "PIT_EDGE_IMMEDIATE":
        parts.append(f"OPEN_PIT_GAP directly ahead ({pit_dist_tiles:.1f}t away, width={pit_w_tiles:.1f}t): must leap across gap")
    elif obs_tag == "TALL_WALL_IMMEDIATE":
        parts.append(f"TALL_PIPE_OR_STAIR blocking directly ahead ({obs_dist_tiles:.1f}t away, height={obs_h_tiles:.1f}t): must jump high")
    elif enemy_tag == "ENEMY_IMMEDIATE":
        parts.append(f"ENEMY approaching directly ahead ({enemy_dist_tiles:.1f}t away): jump to stomp or clear")
    elif obs_tag == "LOW_STEP_IMMEDIATE":
        parts.append(f"LOW_STEP directly ahead ({obs_dist_tiles:.1f}t away, height={obs_h_tiles:.1f}t): hop over")
    elif flag_tag == "FLAG_CLOSE" and on_ground:
        parts.append("FINISH_FLAGPOLE right ahead: leap high to grab flagpole")
    elif not on_ground:
        if vy_norm < 0 and (pit_dist_tiles < 3.5 or (obs_h_tiles >= 2.0 and obs_dist_tiles < 3.0)):
            parts.append("AIRBORNE_RISING over pit or tall pipe: keep holding high jump right")
        else:
            parts.append("AIRBORNE_GLIDING right toward safe ground")
    else:
        parts.append("CLEAR_PATH ahead: safe to sprint right")

    state_text = ". ".join(parts) + "."
    summary = (
        f"obs={obs_dist_tiles:.1f}t(h{obs_h_tiles:.1f}) "
        f"pit={pit_dist_tiles:.1f}t(w{pit_w_tiles:.1f}) "
        f"enm={enemy_dist_tiles:.1f}t "
        f"{'GND' if on_ground else 'AIR'} vx={vx_norm:+.2f}"
    )
    return state_text, cache_key, summary


def extract_structured_perception(engine: GameEngine, stuck_frames: int = 0) -> PerceptionSnapshot:
    """Reads structured world geometry & actors around the hero (Structured Mode)."""
    p = engine.player
    lvl = engine.level
    cam_x = engine.camera_x

    # Player reference column & foot row
    foot_row = max(0, min(lvl.height_tiles - 1, int((p.bottom - 1.0) // TILE_SIZE)))
    front_x = p.right
    front_col = int(front_x // TILE_SIZE)

    # 1. Scan solid obstacles (pipes, stairs, walls) in front of hero up to 10 tiles ahead
    obs_dist_tiles = 10.0
    obs_h_tiles = 0.0
    obs_world_rect: tuple[float, float, float, float] | None = None

    for dc in range(0, 11):
        col = front_col + dc
        if col >= lvl.width_tiles:
            break
        # Look for solid tile at player's body height (foot_row or foot_row - 1)
        # Skip ceiling-only floating blocks that have clear walk-under space!
        blocked_at_body = lvl.is_solid(col, foot_row) or (p.big and lvl.is_solid(col, max(0, foot_row - 1)))
        if blocked_at_body:
            # Measure continuous upward column height above player's feet
            h = 0
            r = foot_row
            while r >= 0 and lvl.is_solid(col, r):
                h += 1
                r -= 1
            dx_px = max(0.0, col * TILE_SIZE - front_x)
            obs_dist_tiles = min(10.0, dx_px / TILE_SIZE)
            obs_h_tiles = min(6.0, float(h))
            obs_world_rect = (col * TILE_SIZE, (foot_row - h + 1) * TILE_SIZE, TILE_SIZE, h * TILE_SIZE)
            break

    # 2. Scan for next pit ahead (missing ground tile on GROUND_ROW)
    pit_dist_tiles = 10.0
    pit_w_tiles = 0.0
    pit_world_rect: tuple[float, float, float, float] | None = None

    start_scan_col = max(0, int((p.center_x) // TILE_SIZE))
    for dc in range(0, 11):
        col = start_scan_col + dc
        if col >= lvl.width_tiles:
            break
        if not lvl.has_ground_at(col):
            # Make sure there isn't a solid stair/platform directly supporting player above this pit
            # (pit 3 has stairs on cols 152 and 155, pit cols 153-154 have nothing solid)
            has_bridge = any(lvl.is_solid(col, r) for r in range(foot_row, GROUND_ROW))
            if not has_bridge:
                w = 0
                c2 = col
                while c2 < lvl.width_tiles and not lvl.has_ground_at(c2):
                    w += 1
                    c2 += 1
                dx_px = max(0.0, col * TILE_SIZE - front_x)
                pit_dist_tiles = min(10.0, dx_px / TILE_SIZE)
                pit_w_tiles = min(5.0, float(w))
                pit_world_rect = (col * TILE_SIZE, GROUND_ROW * TILE_SIZE, w * TILE_SIZE, 2 * TILE_SIZE)
                break

    # 3. Nearest active threat enemy ahead (or slightly overlapping horizontally)
    enemy_dist_tiles = 10.0
    enemy_dy_norm = 0.0
    enemy_approach = 0.0
    nearest_enemy_rect: tuple[float, float, float, float] | None = None

    for e in engine.enemies:
        if not e.alive:
            continue
        dx_px = e.x - front_x
        if dx_px < -TILE_SIZE * 0.4 or dx_px > 10.0 * TILE_SIZE:
            continue
        dist_t = max(0.0, dx_px / TILE_SIZE)
        if dist_t < enemy_dist_tiles:
            enemy_dist_tiles = dist_t
            enemy_dy_norm = max(-1.0, min(1.0, (e.y - p.bottom) / (4.0 * TILE_SIZE)))
            enemy_approach = 1.0 if e.vx < -5.0 else (0.3 if abs(e.vx) <= 5.0 else 0.1)
            nearest_enemy_rect = (e.x, e.y, e.width, e.height)

    # 4. Overhead low block check (within 2.5 tiles above head)
    overhead_low = False
    head_col = max(0, min(lvl.width_tiles - 1, int(p.center_x // TILE_SIZE)))
    head_row = max(0, int(p.y // TILE_SIZE))
    for dr in (1, 2):
        if head_row - dr >= 0 and lvl.is_solid(head_col, head_row - dr):
            overhead_low = True
            break

    # 5. Stuck against obstacle detection
    stuck_wall = (obs_dist_tiles < 0.25 and obs_h_tiles >= 2.2 and abs(p.vx) < 18.0) or (
        stuck_frames >= 16 and obs_dist_tiles < 0.6
    )

    # 6. Flagpole distance
    flag_dist_tiles = max(0.0, min(12.0, (lvl.flagpole_x - p.right) / TILE_SIZE))

    vx_norm = max(-1.0, min(1.0, p.vx / MAX_RUN_SPEED))
    vy_norm = max(-1.0, min(1.0, p.vy / MAX_FALL_SPEED))

    features = [
        1.0 if p.on_ground else 0.0,
        vx_norm,
        vy_norm,
        obs_dist_tiles / 10.0,
        obs_h_tiles / 6.0,
        pit_dist_tiles / 10.0,
        pit_w_tiles / 5.0,
        enemy_dist_tiles / 10.0,
        enemy_dy_norm,
        enemy_approach,
        1.0 if stuck_wall else 0.0,
        1.0 if overhead_low else 0.0,
        flag_dist_tiles / 12.0,
        1.0 if p.big else 0.0,
    ]

    state_text, cache_key, summary = build_semantic_state(
        mode="structured",
        on_ground=p.on_ground,
        vx_norm=vx_norm,
        vy_norm=vy_norm,
        obs_dist_tiles=obs_dist_tiles,
        obs_h_tiles=obs_h_tiles,
        pit_dist_tiles=pit_dist_tiles,
        pit_w_tiles=pit_w_tiles,
        enemy_dist_tiles=enemy_dist_tiles,
        enemy_dy_norm=enemy_dy_norm,
        enemy_approach=enemy_approach,
        stuck_wall=stuck_wall,
        overhead_low=overhead_low,
        flag_dist_tiles=flag_dist_tiles,
        is_big=p.big,
    )

    # Build optional Jev Box references for HUD visualization
    detected_boxes: dict[str, Box] = {}
    overlay_boxes: list[tuple[str, Box, tuple[int, int, int]]] = []

    p_box = _world_rect_to_box(p.x, p.y, p.width, p.height, cam_x)
    if p_box:
        detected_boxes["player"] = p_box
        overlay_boxes.append(("HERO", p_box, (88, 224, 255)))

    primary_candidates: list[tuple[float, str, tuple[float, float, float, float], tuple[int, int, int]]] = []
    if nearest_enemy_rect and enemy_dist_tiles < 5.0:
        primary_candidates.append((enemy_dist_tiles, "ENEMY", nearest_enemy_rect, (255, 86, 140)))
    if pit_world_rect and pit_dist_tiles < 5.0:
        primary_candidates.append((pit_dist_tiles, "PIT", pit_world_rect, (255, 198, 56)))
    if obs_world_rect and obs_dist_tiles < 5.0:
        primary_candidates.append((obs_dist_tiles, "OBSTACLE", obs_world_rect, (92, 244, 134)))

    primary_candidates.sort(key=lambda item: item[0])
    for idx, (_, label, rect, col) in enumerate(primary_candidates):
        b = _world_rect_to_box(*rect, cam_x)
        if b:
            overlay_boxes.append((label, b, col))
            if idx == 0:
                detected_boxes["primary_hazard"] = b

    return PerceptionSnapshot(
        mode="structured",
        features=features,
        state_text=state_text,
        cache_key=cache_key,
        summary=summary,
        detected_boxes=detected_boxes,
        overlay_boxes=overlay_boxes,
    )
