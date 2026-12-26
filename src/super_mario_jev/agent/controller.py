"""Autonomous Level 1 Mario controller translating Jev System One outputs into crisp 60Hz inputs."""

from __future__ import annotations

import threading
from collections import deque

import pygame

from super_mario_jev.agent.questions import build_system_one_request
from super_mario_jev.config import RuntimeConfig
from super_mario_jev.game.engine import ActionInput, GameEngine
from super_mario_jev.game.renderer import HudTelemetry
from super_mario_jev.jev.base import SystemOneBackend
from super_mario_jev.jev.schema import DANGER_LEVELS, SystemOneRequest, SystemOneResponse
from super_mario_jev.perception.structured import PerceptionSnapshot, extract_structured_perception
from super_mario_jev.perception.vision import VisionPerception


class JevMarioController:
    """Queries a local System One backend (Structured or Vision Box mode) and drives Mario."""

    def __init__(self, backend: SystemOneBackend, config: RuntimeConfig) -> None:
        self.backend = backend
        self.config = config
        self.mode: str = config.mode  # "structured" | "vision"
        self.vision = VisionPerception()

        self.total_calls: int = 0
        self.cache_hits: int = 0
        self.latencies_ms: deque[float] = deque(maxlen=200)
        self.last_response: SystemOneResponse | None = None
        self.last_snapshot: PerceptionSnapshot | None = None
        self.last_error: str = ""

        # Action execution state (for crisp jump arcs & run-up backoff)
        self._jump_hold_frames: int = 0
        self._backoff_frames: int = 0
        self._stuck_frames: int = 0
        self._last_player_x: float = 0.0
        self._frame_counter: int = 0
        self._needs_jump_release: bool = False

        # Background thread for non-blocking Ollama calls in windowed mode
        self._lock = threading.Lock()
        self._worker_busy: bool = False

    def reset(self) -> None:
        self.vision.reset()
        self._jump_hold_frames = 0
        self._backoff_frames = 0
        self._stuck_frames = 0
        self._last_player_x = 0.0
        self._frame_counter = 0
        self._needs_jump_release = False
        self.last_response = None
        self.last_snapshot = None
        self.last_error = ""

    def set_backend(self, backend: SystemOneBackend) -> None:
        with self._lock:
            self.backend = backend
            self.last_error = ""

    def toggle_mode(self) -> str:
        self.mode = "vision" if self.mode == "structured" else "structured"
        self.vision.reset()
        return self.mode

    def _query_sync(self, backend: SystemOneBackend, req: SystemOneRequest) -> SystemOneResponse:
        resp = backend.decide(req)
        with self._lock:
            self.last_response = resp
            self.total_calls += 1
            if resp.cached:
                self.cache_hits += 1
            self.latencies_ms.append(resp.latency_ms)
            self.last_error = ""
        return resp

    def _query_async_if_idle(self, backend: SystemOneBackend, req: SystemOneRequest) -> None:
        with self._lock:
            if self._worker_busy:
                return
            self._worker_busy = True

        def _worker() -> None:
            try:
                self._query_sync(backend, req)
            except Exception as exc:
                with self._lock:
                    self.last_error = f"{backend.name} err: {exc}"
            finally:
                with self._lock:
                    self._worker_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def decide_action(
        self,
        engine: GameEngine,
        game_surface: pygame.Surface | None = None,
    ) -> ActionInput:
        """Perceives world (Structured or pure RGB surface), queries Jev backend, returns ActionInput."""
        self._frame_counter += 1
        p = engine.player

        # Track horizontal stuck frames cleanly
        if abs(p.x - self._last_player_x) < 0.35 and p.on_ground:
            self._stuck_frames += 1
        else:
            self._stuck_frames = 0
        self._last_player_x = p.x

        # 1. Extract perception in active mode
        if self.mode == "vision" and game_surface is not None:
            snapshot = self.vision.analyze_surface(game_surface)
        else:
            snapshot = extract_structured_perception(engine, stuck_frames=self._stuck_frames)
        self.last_snapshot = snapshot

        # 2. Query System One backend
        should_query = (
            self.last_response is None
            or self._frame_counter % max(1, self.config.decision_interval_frames) == 0
            or snapshot.cache_key != (self.last_response.raw_answers.get("_key") if self.last_response else None)
        )

        with self._lock:
            active_backend = self.backend

        if should_query:
            req = build_system_one_request(snapshot)
            # Local sub-ms backends ALWAYS run synchronously; Ollama runs sync when requested, else async
            is_fast_local = active_backend.name in ("local-neural", "local-fast")
            if is_fast_local or self.config.sync_decisions or self.config.headless:
                try:
                    resp = self._query_sync(active_backend, req)
                    resp.raw_answers["_key"] = snapshot.cache_key
                except Exception as exc:
                    self.last_error = f"{active_backend.name} err: {exc}"
            else:
                self._query_async_if_idle(active_backend, req)

        with self._lock:
            resp = self.last_response

        if resp is None:
            return ActionInput(right=True, run=True)

        return self._translate_response_to_input(engine, resp)

    def _translate_response_to_input(self, engine: GameEngine, resp: SystemOneResponse) -> ActionInput:
        p = engine.player
        choice = resp.action.choice
        must_jump = resp.must_jump.noul
        danger = resp.danger_level.score

        # Manage ongoing backoff maneuver (gain clean run-up distance in front of tall pipe)
        if self._backoff_frames > 0:
            self._backoff_frames -= 1
            return ActionInput(left=True, right=False, jump=False, run=False)

        if choice == "BACK_OFF" and p.on_ground:
            self._backoff_frames = 14
            self._jump_hold_frames = 0
            return ActionInput(left=True, right=False, jump=False, run=False)

        # Trigger new jump on ground immediately (no wasted landing frames!)
        want_high = choice == "JUMP_HIGH" or (must_jump >= 0.78 and danger >= 2.1)
        want_short = choice == "JUMP_SHORT" or (must_jump >= 0.58 and not want_high)

        if p.on_ground and (want_high or want_short):
            # Shorter crisp hop if under low ceiling to avoid brick bonk
            low_ceil = bool(self.last_snapshot and self.last_snapshot.features[11] > 0.5)
            self._jump_hold_frames = 26 if want_high else (5 if low_ceil else 9)
            return ActionInput(right=True, run=True, jump=True)

        # Continue holding jump in mid-air while ascending for desired arc height
        if not p.on_ground:
            if self._jump_hold_frames > 0 and p.vy < 0.0:
                self._jump_hold_frames -= 1
                return ActionInput(right=True, run=True, jump=True)
            if choice == "JUMP_HIGH" and p.vy < -60.0:
                return ActionInput(right=True, run=True, jump=True)
            self._jump_hold_frames = 0
            if choice == "WAIT_HOLD":
                # Air-brake slightly when landing near an enemy
                return ActionInput(left=(p.vx > 110.0), right=(p.vx < 40.0), run=False, jump=False)
            if choice == "BACK_OFF":
                return ActionInput(left=True, right=False, run=False, jump=False)
            return ActionInput(right=True, run=True, jump=False)

        # Grounded cruising
        self._jump_hold_frames = 0
        if choice == "WAIT_HOLD":
            return ActionInput(right=True, run=False, jump=False)
        return ActionInput(right=True, run=True, jump=False)

    def build_hud(self, auto_play: bool, fps: float, show_boxes: bool, paused: bool) -> HudTelemetry:
        with self._lock:
            resp = self.last_response
            backend_name = self.backend.name
            model_name = self.backend.model_name
            total_calls = self.total_calls
            err = self.last_error
        snap = self.last_snapshot

        if resp is not None:
            d_idx = max(0, min(3, int(round(resp.danger_level.score))))
            danger_label = ("SAFE", "APPROACH", "HAZARD", "CRITICAL")[d_idx]
            return HudTelemetry(
                backend_name=resp.backend,
                model_name=resp.model,
                perception_mode=self.mode,
                auto_play=auto_play,
                chosen_action=resp.action.choice,
                action_probs=dict(resp.action.probabilities),
                choice_confidence=resp.action.confidence,
                must_jump_noul=resp.must_jump.noul,
                danger_score=resp.danger_level.score,
                danger_label=danger_label,
                latency_ms=resp.latency_ms,
                total_calls=total_calls,
                fps=fps,
                state_summary=snap.summary if snap else "",
                vision_boxes=snap.overlay_boxes if snap else [],
                show_vision_boxes=show_boxes,
                paused=paused,
                status_note=err or ("OLLAMA CACHED" if resp.cached else ""),
            )

        return HudTelemetry(
            backend_name=backend_name,
            model_name=model_name,
            perception_mode=self.mode,
            auto_play=auto_play,
            fps=fps,
            state_summary=snap.summary if snap else "Waiting for first System One decision...",
            vision_boxes=snap.overlay_boxes if snap else [],
            show_vision_boxes=show_boxes,
            paused=paused,
            status_note=err,
        )

    @property
    def avg_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return sum(self.latencies_ms) / len(self.latencies_ms)
