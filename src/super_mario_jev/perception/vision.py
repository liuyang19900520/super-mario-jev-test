"""Pure RGB Framebuffer Vision Detector producing genuine Jev Box(top, bottom, left, right) outputs.

IMPORTANT: This module NEVER reads enemy/pipe/pit/level arrays from GameEngine!
It operates strictly on the rendered Pygame RGB pixel framebuffer (`800 x 480`),
downsampled 2x to `400 x 240` for sub-2ms pure-NumPy vectorized localization.
"""

from __future__ import annotations

import numpy as np
import pygame

from super_mario_jev.config import GAME_VIEW_HEIGHT, GAME_VIEW_WIDTH, GROUND_ROW, TILE_SIZE
from super_mario_jev.jev.schema import Box
from super_mario_jev.perception.structured import PerceptionSnapshot, build_semantic_state


def _find_1d_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Returns list of (start, end_exclusive) contiguous True runs of length >= min_len."""
    if not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def _extract_2d_boxes(
    mask: np.ndarray,
    min_w: int,
    min_h: int,
    min_pixels: int,
    h_img: int,
    w_img: int,
    merge_gap: int = 3,
    merge_y_gap: int = 4,
) -> list[Box]:
    """Fast pure-NumPy horizontal projection + vertical bounding box extractor."""
    col_has = np.any(mask, axis=0)
    raw_runs = _find_1d_runs(col_has, 1)
    if not raw_runs:
        return []

    # Merge tiny horizontal gaps inside a single sprite (e.g. two eyes/legs)
    merged: list[tuple[int, int]] = [raw_runs[0]]
    for s, e in raw_runs[1:]:
        ps, pe = merged[-1]
        if s - pe <= merge_gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    boxes: list[Box] = []
    for x1, x2 in merged:
        if (x2 - x1) < min_w:
            continue
        sub = mask[:, x1:x2]
        row_has = np.any(sub, axis=1)
        raw_y = _find_1d_runs(row_has, 1)
        if not raw_y:
            continue
        merged_y: list[tuple[int, int]] = [raw_y[0]]
        for ys, ye in raw_y[1:]:
            pys, pye = merged_y[-1]
            if ys - pye <= merge_y_gap:
                merged_y[-1] = (pys, ye)
            else:
                merged_y.append((ys, ye))
        for y1, y2 in merged_y:
            if (y2 - y1) < min_h:
                continue
            area = int(np.count_nonzero(sub[y1:y2, :]))
            if area < min_pixels:
                continue
            boxes.append(
                Box(
                    top=y1 / h_img,
                    bottom=y2 / h_img,
                    left=x1 / w_img,
                    right=x2 / w_img,
                )
            )
    return boxes


class VisionPerception:
    """Stateful pure-RGB pixel perception engine emitting standard Jev Box coordinates."""

    def __init__(self) -> None:
        self._prev_player_cx: float | None = None
        self._prev_player_cy: float | None = None
        self._prev_player_box: Box | None = None
        self._stuck_frames: int = 0

    def reset(self) -> None:
        self._prev_player_cx = None
        self._prev_player_cy = None
        self._prev_player_box = None
        self._stuck_frames = 0

    def analyze_surface(self, game_surface: pygame.Surface) -> PerceptionSnapshot:
        """Scans raw RGB pixels from `game_surface` -> returns Jev Boxes + tactical features."""
        # surfarray.array3d returns (W, H, 3); downsample by 2x -> (240, 400, 3) for <1.5ms CPU speed
        raw = pygame.surfarray.array3d(game_surface)
        img = raw[::2, ::2, :].transpose(1, 0, 2)  # (H=240, W=400, 3)
        h_img, w_img, _ = img.shape
        tile_px = TILE_SIZE / 2.0  # 16 px in downsampled space

        r = img[:, :, 0].astype(np.int16)
        g = img[:, :, 1].astype(np.int16)
        b = img[:, :, 2].astype(np.int16)

        # 1. Detect Hero via signature crimson red cap/shirt + cobalt blue overalls (unique in palette!)
        hero_red = (r > 200) & (g < 68) & (b < 68)
        hero_blue = (r < 65) & (g > 68) & (g < 118) & (b > 195)
        hero_mask = hero_red | hero_blue
        hero_boxes = _extract_2d_boxes(
            hero_mask, min_w=4, min_h=5, min_pixels=20, h_img=h_img, w_img=w_img, merge_gap=5, merge_y_gap=6
        )

        player_box: Box | None = None
        if hero_boxes:
            # Prefer cluster containing actual crimson red pixels (hero cap/shirt)
            def _hero_score(bx: Box) -> float:
                x1 = max(0, int(bx.left * w_img))
                x2 = min(w_img, int(bx.right * w_img) + 1)
                y1 = max(0, int(bx.top * h_img))
                y2 = min(h_img, int(bx.bottom * h_img) + 1)
                red_cnt = int(np.count_nonzero(hero_red[y1:y2, x1:x2]))
                return red_cnt * 4.0 + (bx.width * bx.height * w_img * h_img)

            best = max(hero_boxes, key=_hero_score)
            x1 = max(0, int(best.left * w_img) - 1)
            x2 = min(w_img, int(best.right * w_img) + 1)
            y1 = max(0, int(best.top * h_img))
            # Include boots right beneath overalls (+2 downsampled px = +4 full px)
            y2 = min(h_img, int(best.bottom * h_img) + 2)
            player_box = Box(
                top=y1 / h_img,
                bottom=y2 / h_img,
                left=x1 / w_img,
                right=x2 / w_img,
            )
            self._prev_player_box = player_box
        elif self._prev_player_box is not None:
            # Invincibility blink frame fallback
            player_box = self._prev_player_box
        else:
            player_box = Box(top=0.75, bottom=0.87, left=0.10, right=0.14)

        p_left_px = player_box.left * w_img
        p_right_px = player_box.right * w_img
        p_top_px = player_box.top * h_img
        p_bot_px = player_box.bottom * h_img
        p_cx_px = (p_left_px + p_right_px) * 0.5
        p_cy_px = (p_top_px + p_bot_px) * 0.5
        is_big = (p_bot_px - p_top_px) > (tile_px * 1.15)

        # Estimate velocity from visual displacement (note: camera scrolls at player speed once mid-screen)
        if self._prev_player_cx is not None and self._prev_player_cy is not None:
            dvx_px = p_cx_px - self._prev_player_cx
            dvy_px = p_cy_px - self._prev_player_cy
            # When camera tracks hero near x ~ 34% screen, hero screen x stays stable while moving right!
            vx_norm = 0.72 if (abs(dvx_px) < 1.2 and p_cx_px > w_img * 0.28) else max(-1.0, min(1.0, dvx_px / 4.5))
            vy_norm = max(-1.0, min(1.0, dvy_px / 6.0))
        else:
            vx_norm = 0.0
            vy_norm = 0.0
        self._prev_player_cx = p_cx_px
        self._prev_player_cy = p_cy_px

        # Sky pixel mask (used for Pit detection & solid-below grounded detection)
        sky_mask = (np.abs(r - 107) < 22) & (np.abs(g - 148) < 22) & (np.abs(b - 252) < 22)

        # Check grounded directly from RGB pixels right under player's feet!
        foot_y_lo = min(h_img - 1, int(p_bot_px))
        foot_y_hi = min(h_img, foot_y_lo + 4)
        fx1 = max(0, int(p_left_px) + 1)
        fx2 = min(w_img, int(p_right_px) - 1)
        if foot_y_hi > foot_y_lo and fx2 > fx1:
            below_sky_ratio = float(np.mean(sky_mask[foot_y_lo:foot_y_hi, fx1:fx2]))
            on_ground = below_sky_ratio < 0.45 and abs(vy_norm) < 0.25
        else:
            on_ground = False

        # 2. Detect Pits from ground band RGB rows (rows 13..14): missing terracotta ground!
        gnd_y1 = int(GROUND_ROW * tile_px) + 2
        gnd_y2 = min(h_img, int((GROUND_ROW + 1.5) * tile_px))
        ground_terracotta = (r > 150) & (g > 70) & (g < 165) & (b < 90)
        pit_col_mask = np.mean(ground_terracotta[gnd_y1:gnd_y2, :], axis=0) < 0.25
        pit_runs = _find_1d_runs(pit_col_mask, min_len=int(tile_px * 0.8))
        pit_boxes = [
            Box(top=GROUND_ROW * tile_px / h_img, bottom=1.0, left=x1 / w_img, right=x2 / w_img)
            for x1, x2 in pit_runs
        ]

        # 3. Detect Pipes via arcade emerald green signature (strictly separated from pastel hills!)
        pipe_mask = (g > 150) & (r < 72) & (b < 82)
        pipe_boxes = _extract_2d_boxes(pipe_mask, min_w=10, min_h=12, min_pixels=80, h_img=h_img, w_img=w_img, merge_gap=4)

        # 4. Detect Stone Stairs via granite stone signature in upper-to-ground band
        stair_mask = (np.abs(r - 156) < 20) & (np.abs(g - 136) < 20) & (np.abs(b - 116) < 20) & ((r - b) > 25)
        stair_mask[gnd_y1:, :] = False
        # Exclude castle background far right of flagpole if any
        stair_boxes = _extract_2d_boxes(stair_mask, min_w=6, min_h=8, min_pixels=36, h_img=h_img, w_img=w_img, merge_gap=2)

        # 5. Detect Enemies: Plum Walkers + Cyan Shellbacks
        walker_mask = (r > 128) & (g < 65) & (b > 108)
        shell_mask = (r < 48) & (g > 164) & (b > 178)
        walker_boxes = _extract_2d_boxes(walker_mask, min_w=5, min_h=4, min_pixels=18, h_img=h_img, w_img=w_img, merge_gap=3)
        shell_boxes = _extract_2d_boxes(shell_mask, min_w=5, min_h=4, min_pixels=18, h_img=h_img, w_img=w_img, merge_gap=3)
        enemy_boxes = walker_boxes + shell_boxes

        # 6. Detect Flagpole pennant (bright emerald-mint flag)
        flag_mask = (np.abs(r - 42) < 22) & (np.abs(g - 216) < 25) & (np.abs(b - 110) < 25)
        flag_boxes = _extract_2d_boxes(flag_mask, min_w=5, min_h=4, min_pixels=16, h_img=h_img, w_img=w_img, merge_gap=3)

        # --- Convert pure Vision Boxes into normalized tactical features ---
        obs_dist_tiles = 10.0
        obs_h_tiles = 0.0
        primary_obs_box: Box | None = None

        # Combine pipes + stairs as forward solid obstacles
        # For stairs, scan column-by-column right of hero to get exact step height directly ahead!
        for pb in pipe_boxes:
            dx_px = pb.left * w_img - p_right_px
            if -4.0 <= dx_px <= 10.0 * tile_px:
                # Only counts if pipe top is above player's feet (minus small margin)
                if pb.top * h_img < p_bot_px - 4.0:
                    dist_t = max(0.0, dx_px / tile_px)
                    h_t = max(0.5, min(6.0, (p_bot_px - pb.top * h_img) / tile_px))
                    if dist_t < obs_dist_tiles:
                        obs_dist_tiles = dist_t
                        obs_h_tiles = h_t
                        primary_obs_box = pb

        # Scan stair mask ahead of player at body height (handles multi-step pyramid accurately!)
        scan_x1 = max(0, int(p_right_px))
        scan_x2 = min(w_img, int(p_right_px + 10.0 * tile_px))
        body_y_lo = max(0, int(p_bot_px - tile_px * 0.9))
        body_y_hi = min(h_img, int(p_bot_px - 2))
        if scan_x2 > scan_x1 and body_y_hi > body_y_lo:
            stair_hit_cols = np.flatnonzero(np.any(stair_mask[body_y_lo:body_y_hi, scan_x1:scan_x2], axis=0))
            if stair_hit_cols.size > 0:
                first_col = scan_x1 + int(stair_hit_cols[0])
                dx_px = max(0.0, first_col - p_right_px)
                dist_t = dx_px / tile_px
                # Measure local step height at this column
                ys = np.flatnonzero(stair_mask[:, first_col])
                top_y = int(ys[0]) if ys.size > 0 else body_y_lo
                h_t = max(0.8, min(6.0, (p_bot_px - top_y) / tile_px))
                if dist_t < obs_dist_tiles:
                    obs_dist_tiles = dist_t
                    obs_h_tiles = h_t
                    primary_obs_box = Box(
                        top=top_y / h_img,
                        bottom=min(1.0, p_bot_px / h_img),
                        left=first_col / w_img,
                        right=min(1.0, (first_col + tile_px) / w_img),
                    )

        # Nearest pit ahead from pure RGB pit boxes
        pit_dist_tiles = 10.0
        pit_w_tiles = 0.0
        primary_pit_box: Box | None = None
        for pit in pit_boxes:
            dx_px = pit.left * w_img - p_right_px
            if -tile_px * 0.5 <= dx_px <= 10.0 * tile_px:
                dist_t = max(0.0, dx_px / tile_px)
                if dist_t < pit_dist_tiles:
                    pit_dist_tiles = dist_t
                    pit_w_tiles = min(5.0, (pit.width * w_img) / tile_px)
                    primary_pit_box = pit

        # Nearest enemy ahead from pure RGB enemy boxes
        enemy_dist_tiles = 10.0
        enemy_dy_norm = 0.0
        enemy_approach = 0.0
        primary_enemy_box: Box | None = None
        for eb in enemy_boxes:
            dx_px = eb.left * w_img - p_right_px
            if -tile_px * 0.3 <= dx_px <= 10.0 * tile_px:
                dist_t = max(0.0, dx_px / tile_px)
                if dist_t < enemy_dist_tiles:
                    enemy_dist_tiles = dist_t
                    enemy_dy_norm = max(-1.0, min(1.0, (eb.top * h_img - p_bot_px) / (4.0 * tile_px)))
                    enemy_approach = 1.0
                    primary_enemy_box = eb

        # Flagpole distance from pure RGB flag box
        flag_dist_tiles = 12.0
        primary_flag_box: Box | None = None
        for fb in flag_boxes:
            dx_px = fb.left * w_img - p_right_px
            if dx_px >= -tile_px:
                flag_dist_tiles = max(0.0, min(12.0, dx_px / tile_px))
                primary_flag_box = fb
                break

        # Stuck detection via visual proximity to tall obstacle
        if obs_dist_tiles < 0.35 and obs_h_tiles >= 2.2 and on_ground:
            self._stuck_frames += 1
        else:
            self._stuck_frames = 0
        stuck_wall = self._stuck_frames >= 10

        # Overhead block detection from non-sky pixels directly above hero
        ov_y1 = max(0, int(p_top_px - tile_px * 2.2))
        ov_y2 = max(0, int(p_top_px - 4))
        ov_x1 = max(0, int(p_left_px))
        ov_x2 = min(w_img, int(p_right_px))
        overhead_low = False
        if ov_y2 > ov_y1 and ov_x2 > ov_x1:
            overhead_low = float(np.mean(~sky_mask[ov_y1:ov_y2, ov_x1:ov_x2])) > 0.35

        features = [
            1.0 if on_ground else 0.0,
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
            1.0 if is_big else 0.0,
        ]

        state_text, cache_key, summary = build_semantic_state(
            mode="vision",
            on_ground=on_ground,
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
            is_big=is_big,
        )

        # Assemble Jev Box overlays for live visual rendering
        detected_boxes: dict[str, Box] = {"player": player_box}
        overlay_boxes: list[tuple[str, Box, tuple[int, int, int]]] = [("HERO", player_box, (88, 224, 255))]

        hazards: list[tuple[float, str, Box, tuple[int, int, int]]] = []
        for eb in enemy_boxes:
            overlay_boxes.append(("ENEMY", eb, (255, 86, 140)))
        if primary_enemy_box and enemy_dist_tiles < 5.0:
            hazards.append((enemy_dist_tiles, "ENEMY", primary_enemy_box, (255, 86, 140)))

        for pb in pipe_boxes:
            overlay_boxes.append(("PIPE", pb, (92, 244, 134)))
        if primary_obs_box and obs_dist_tiles < 5.0:
            hazards.append((obs_dist_tiles, "OBSTACLE", primary_obs_box, (92, 244, 134)))

        for pit in pit_boxes:
            overlay_boxes.append(("PIT", pit, (255, 198, 56)))
        if primary_pit_box and pit_dist_tiles < 5.0:
            hazards.append((pit_dist_tiles, "PIT", primary_pit_box, (255, 198, 56)))

        if primary_flag_box:
            overlay_boxes.append(("FLAG", primary_flag_box, (140, 255, 160)))
            detected_boxes["flagpole"] = primary_flag_box

        hazards.sort(key=lambda item: item[0])
        if hazards:
            detected_boxes["primary_hazard"] = hazards[0][2]

        return PerceptionSnapshot(
            mode="vision",
            features=features,
            state_text=state_text,
            cache_key=cache_key,
            summary=f"[RGB] {summary}",
            detected_boxes=detected_boxes,
            overlay_boxes=overlay_boxes,
        )
