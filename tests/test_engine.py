"""Unit tests for the clean-room Level 1-1 physics and simulation engine."""

from super_mario_jev.config import DT, GROUND_ROW, TILE_SIZE
from super_mario_jev.game.engine import ActionInput, GameEngine, GameStatus
from super_mario_jev.game.level1 import TileType


def test_level1_has_iconic_structures():
    engine = GameEngine()
    lvl = engine.level
    assert lvl.width_tiles >= 200
    assert len(lvl.pipes) >= 4
    assert len(lvl.pits) == 3
    assert len(lvl.enemy_spawns) >= 12
    assert lvl.flagpole_col > 180
    # Verify pit actually has empty ground
    pit_start, pit_end = lvl.pits[0]
    for col in range(pit_start, pit_end + 1):
        assert lvl.get_tile(col, GROUND_ROW) == TileType.EMPTY


def test_player_runs_right_and_jumps():
    engine = GameEngine()
    start_x = engine.player.x
    start_y = engine.player.y

    for _ in range(15):
        engine.step(ActionInput(right=True, run=True), DT)
    assert engine.player.x > start_x + 40.0
    assert engine.player.on_ground

    engine.step(ActionInput(right=True, jump=True, run=True), DT)
    assert not engine.player.on_ground
    for _ in range(15):
        engine.step(ActionInput(right=True, jump=True, run=True), DT)
    assert engine.player.y < start_y - 60.0


def test_enemy_stomp_awards_score_and_bounces():
    engine = GameEngine()
    enemy = engine.enemies[0]
    enemy.active = True
    # Place hero directly above enemy falling down
    engine.player.x = enemy.x
    engine.player.y = enemy.y - engine.player.height - 4.0
    engine.player.vy = 220.0
    engine.player.on_ground = False

    for _ in range(6):
        engine.step(ActionInput(), DT)
        if not enemy.alive:
            break

    assert not enemy.alive
    assert engine.enemies_stomped >= 1
    assert engine.score >= 100
    assert engine.player.vy < 0.0  # Bounce upward


def test_flagpole_triggers_win_sequence():
    engine = GameEngine()
    engine.player.x = engine.level.flagpole_x - engine.player.width - 10.0
    engine.player.y = (GROUND_ROW - 4) * TILE_SIZE
    engine.player.vx = 180.0

    for _ in range(260):
        engine.step(ActionInput(right=True), DT)
        if engine.status == GameStatus.WON:
            break

    assert engine.status == GameStatus.WON
    assert engine.score >= 500
