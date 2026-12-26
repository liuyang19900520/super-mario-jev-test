"""Tests for pure-RGB Framebuffer Vision Box localization (no game-memory access)."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from super_mario_jev.config import GAME_VIEW_WIDTH, TILE_SIZE
from super_mario_jev.game.engine import GameEngine
from super_mario_jev.game.renderer import GameRenderer
from super_mario_jev.perception.vision import VisionPerception


def test_vision_detects_hero_pipe_and_enemy_from_raw_rgb():
    pygame.init()
    try:
        engine = GameEngine()
        renderer = GameRenderer()
        vision = VisionPerception()

        # Position hero right before Pipe 1 (col 28) with walker nearby
        engine.player.x = 24.0 * TILE_SIZE
        engine.camera_x = max(0.0, engine.player.x - GAME_VIEW_WIDTH * 0.34)
        engine.enemies[0].active = True
        engine.enemies[0].x = 26.5 * TILE_SIZE

        surf = renderer.render_game_only(engine)
        snap = vision.analyze_surface(surf)

        assert snap.mode == "vision"
        assert "player" in snap.detected_boxes
        labels = {lbl for lbl, _, _ in snap.overlay_boxes}
        assert "HERO" in labels
        assert "PIPE" in labels
        assert "ENEMY" in labels
        assert len(snap.features) == 14
        # Pipe is ~3.5 tiles ahead -> feature index 3 (obs_dist / 10) < 0.6
        assert snap.features[3] < 0.6
        # Enemy is ~2 tiles ahead -> feature index 7 (enemy_dist / 10) < 0.45
        assert snap.features[7] < 0.45
    finally:
        pygame.quit()


def test_vision_detects_pit_from_sky_gap_in_ground_band():
    pygame.init()
    try:
        engine = GameEngine()
        renderer = GameRenderer()
        vision = VisionPerception()

        # Place hero right before Pit 1 (cols 67..68)
        engine.player.x = 64.0 * TILE_SIZE
        engine.camera_x = max(0.0, engine.player.x - GAME_VIEW_WIDTH * 0.34)

        surf = renderer.render_game_only(engine)
        snap = vision.analyze_surface(surf)

        labels = {lbl for lbl, _, _ in snap.overlay_boxes}
        assert "PIT" in labels
        assert snap.features[5] < 0.45  # pit_dist / 10.0
    finally:
        pygame.quit()
