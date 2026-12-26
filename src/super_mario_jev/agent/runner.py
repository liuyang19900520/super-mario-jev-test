"""Interactive Pygame desktop runner and headless benchmark/verification runner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pygame

from super_mario_jev.agent.controller import JevMarioController
from super_mario_jev.config import DT, FPS, WINDOW_HEIGHT, WINDOW_WIDTH, RuntimeConfig
from super_mario_jev.game.engine import ActionInput, GameEngine, GameStatus
from super_mario_jev.game.renderer import GameRenderer
from super_mario_jev.jev.factory import BackendManager


@dataclass
class RunResult:
    cleared: bool
    status: str
    backend: str
    model: str
    mode: str
    progress: float
    score: int
    coins: int
    enemies_stomped: int
    elapsed_game_s: float
    frames: int
    total_calls: int
    cache_hits: int
    avg_latency_ms: float
    death_reason: str = ""


def _read_manual_keys() -> ActionInput:
    keys = pygame.key.get_pressed()
    return ActionInput(
        left=bool(keys[pygame.K_LEFT] or keys[pygame.K_a]),
        right=bool(keys[pygame.K_RIGHT] or keys[pygame.K_d]),
        jump=bool(keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w]),
        run=bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]),
    )


def run_headless(config: RuntimeConfig) -> RunResult:
    """Runs Level 1-1 headlessly (supports BOTH Structured & Pure-RGB Vision modes + GIF/PNG capture)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()

    manager = BackendManager(config)
    engine = GameEngine()
    renderer = GameRenderer()
    controller = JevMarioController(manager.current, config)

    frame_surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
    max_frames = int(config.max_seconds * FPS)

    gif_frames: list[bytes] = []
    screenshot_targets: dict[str, bool] = {}
    screenshot_path: Path | None = None
    if config.screenshot_dir:
        screenshot_path = Path(config.screenshot_dir)
        screenshot_path.mkdir(parents=True, exist_ok=True)
        screenshot_targets = {"start": False, "pipes": False, "mid": False, "clear": False}

    try:
        while engine.frame_count < max_frames:
            if engine.status in (GameStatus.WON, GameStatus.GAME_OVER):
                # Render final victory/game-over banner frame
                hud = controller.build_hud(True, FPS, config.show_vision_boxes, False)
                renderer.render_frame(frame_surface, engine, hud)
                if screenshot_path and not screenshot_targets.get("clear", True):
                    pygame.image.save(frame_surface, str(screenshot_path / f"{config.mode}_clear.png"))
                    screenshot_targets["clear"] = True
                if config.record_gif:
                    for _ in range(12):
                        gif_frames.append(pygame.image.tobytes(frame_surface, "RGB"))
                break

            game_surf = renderer.render_game_only(engine) if controller.mode == "vision" else None
            action = controller.decide_action(engine, game_surface=game_surf)
            engine.step(action, dt=DT)

            # Optional screenshot & GIF recording
            need_full_render = bool(config.record_gif and engine.frame_count % 6 == 0)
            save_tag: str | None = None
            if screenshot_path:
                if not screenshot_targets["start"] and engine.frame_count >= 18:
                    save_tag = "start"
                elif not screenshot_targets["pipes"] and engine.progress >= 0.24:
                    save_tag = "pipes"
                elif not screenshot_targets["mid"] and engine.progress >= 0.58:
                    save_tag = "mid"
                if save_tag:
                    need_full_render = True

            if need_full_render:
                hud = controller.build_hud(True, FPS, config.show_vision_boxes, False)
                renderer.render_frame(frame_surface, engine, hud)
                if save_tag and screenshot_path:
                    pygame.image.save(frame_surface, str(screenshot_path / f"{config.mode}_{save_tag}.png"))
                    screenshot_targets[save_tag] = True
                if config.record_gif and engine.frame_count % 6 == 0:
                    gif_frames.append(pygame.image.tobytes(frame_surface, "RGB"))

        if config.record_gif and gif_frames:
            _save_gif(gif_frames, (WINDOW_WIDTH, WINDOW_HEIGHT), Path(config.record_gif))

        return RunResult(
            cleared=(engine.status == GameStatus.WON),
            status=engine.status.value,
            backend=manager.current.name,
            model=manager.current.model_name,
            mode=controller.mode,
            progress=engine.progress,
            score=engine.score,
            coins=engine.coin_count,
            enemies_stomped=engine.enemies_stomped,
            elapsed_game_s=engine.elapsed_time,
            frames=engine.frame_count,
            total_calls=controller.total_calls,
            cache_hits=controller.cache_hits,
            avg_latency_ms=controller.avg_latency_ms,
            death_reason=engine.death_reason,
        )
    finally:
        manager.close()
        pygame.quit()


def run_windowed(config: RuntimeConfig) -> RunResult:
    """Runs interactive Pygame desktop window with live Jev System One HUD & hotkeys."""
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Super Mario Jev Test — Local System One Agent (Level 1-1)")
    clock = pygame.time.Clock()

    manager = BackendManager(config)
    engine = GameEngine()
    renderer = GameRenderer()
    controller = JevMarioController(manager.current, config)

    auto_play = config.auto_play
    show_boxes = config.show_vision_boxes
    paused = False
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        engine.reset()
                        controller.reset()
                    elif event.key == pygame.K_p:
                        paused = not paused
                    elif event.key == pygame.K_a:
                        auto_play = not auto_play
                    elif event.key == pygame.K_m:
                        controller.toggle_mode()
                    elif event.key == pygame.K_v:
                        show_boxes = not show_boxes
                    elif event.key == pygame.K_b:
                        new_backend = manager.cycle()
                        controller.set_backend(new_backend)

            if not paused:
                if engine.status in (GameStatus.PLAYING, GameStatus.FLAG_SLIDE):
                    if auto_play:
                        game_surf = renderer.render_game_only(engine) if controller.mode == "vision" else None
                        action = controller.decide_action(engine, game_surface=game_surf)
                    else:
                        action = _read_manual_keys()
                    engine.step(action, dt=DT)

            fps = clock.get_fps() or float(FPS)
            hud = controller.build_hud(auto_play, fps, show_boxes, paused)
            renderer.render_frame(screen, engine, hud)
            pygame.display.flip()
            clock.tick(FPS)

        return RunResult(
            cleared=(engine.status == GameStatus.WON),
            status=engine.status.value,
            backend=manager.current.name,
            model=manager.current.model_name,
            mode=controller.mode,
            progress=engine.progress,
            score=engine.score,
            coins=engine.coin_count,
            enemies_stomped=engine.enemies_stomped,
            elapsed_game_s=engine.elapsed_time,
            frames=engine.frame_count,
            total_calls=controller.total_calls,
            cache_hits=controller.cache_hits,
            avg_latency_ms=controller.avg_latency_ms,
            death_reason=engine.death_reason,
        )
    finally:
        manager.close()
        pygame.quit()


def _save_gif(raw_frames: list[bytes], size: tuple[int, int], out_path: Path) -> None:
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_w = 640
    target_h = int(size[1] * (target_w / size[0]))
    pil_frames = [
        Image.frombytes("RGB", size, raw)
        .resize((target_w, target_h), Image.Resampling.NEAREST)
        .quantize(colors=96, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for raw in raw_frames
    ]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=90,
        loop=0,
        optimize=True,
    )
