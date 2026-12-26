"""Deterministic calibrated probabilistic System One engine (zero-dependency baseline & teacher).

Operates on the normalized 14-feature perception vector (derived identically from
EITHER Structured world perception OR pure-RGB Vision Box detection), producing
calibrated Jev primitives (`Choice`, `Noul`, `Score`, `Box`) in < 0.2 ms.
"""

from __future__ import annotations

import math
import time

from super_mario_jev.jev.base import SystemOneBackend
from super_mario_jev.jev.schema import (
    ACTION_CHOICES,
    DANGER_LEVELS,
    BoxAnswer,
    ChoiceAnswer,
    NoulAnswer,
    ScoreAnswer,
    SystemOneRequest,
    SystemOneResponse,
)

# Feature index map (shared by structured.py, vision.py, local_fast.py, local_neural.py)
# All distances are normalized in tiles / 10.0 (clipped to [0.0, 1.0], where 1.0 means >= 10 tiles / far)
F_ON_GROUND = 0       # 1.0 if grounded else 0.0
F_VX_NORM = 1         # vx / MAX_RUN_SPEED in [-1, 1]
F_VY_NORM = 2         # vy / MAX_FALL_SPEED in [-1, 1]
F_OBS_DIST = 3        # distance to solid obstacle/pipe/stair ahead (tiles / 10.0)
F_OBS_HEIGHT = 4      # height of that obstacle above feet (tiles / 6.0)
F_PIT_DIST = 5        # distance to next pit leading edge (tiles / 10.0)
F_PIT_WIDTH = 6       # width of next pit (tiles / 5.0)
F_ENEMY_DIST = 7      # horizontal distance to nearest threat enemy ahead (tiles / 10.0)
F_ENEMY_DY = 8        # vertical delta (enemy_y - player_bottom) / (4*TILE), >0 below, <0 above
F_ENEMY_APPROACH = 9  # 1.0 if enemy moving toward player or fast sliding, else 0.3/0.0
F_STUCK_WALL = 10     # 1.0 if pressed against tall wall with near-zero vx
F_OVERHEAD_LOW = 11   # 1.0 if low block overhead within 2.5 tiles
F_FLAG_DIST = 12      # distance to flagpole (tiles / 12.0, 0..1)
F_IS_BIG = 13         # 1.0 if powered-up big hero else 0.0


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class LocalFastBackend(SystemOneBackend):
    """Calibrated probabilistic System One reference engine (<0.2 ms, 100% offline/free)."""

    name = "local-fast"
    model_name = "system-one-calibrated-v1"

    def evaluate_features(self, f: list[float]) -> tuple[list[float], float, list[float]]:
        """Computes (action_probs[5], must_jump_prob, danger_probs[4]) from the 14-feature vector."""
        if len(f) < 14:
            f = list(f) + [0.0] * (14 - len(f))

        on_ground = f[F_ON_GROUND] > 0.5
        vx = f[F_VX_NORM]
        vy = f[F_VY_NORM]
        obs_dist = f[F_OBS_DIST] * 10.0      # tiles
        obs_h = f[F_OBS_HEIGHT] * 6.0        # tiles
        pit_dist = f[F_PIT_DIST] * 10.0      # tiles
        pit_w = f[F_PIT_WIDTH] * 5.0         # tiles
        enemy_dist = f[F_ENEMY_DIST] * 10.0  # tiles
        enemy_dy = f[F_ENEMY_DY]
        enemy_approach = f[F_ENEMY_APPROACH]
        stuck = f[F_STUCK_WALL] > 0.5
        flag_dist = f[F_FLAG_DIST] * 12.0

        # Base logits for [RUN_RIGHT, JUMP_SHORT, JUMP_HIGH, WAIT_HOLD, BACK_OFF]
        logits = [2.2, -1.5, -1.5, -2.5, -3.5]
        jump_logit = -3.0
        danger_raw = 0.15

        # 1. Final sprint into flagpole — jump high when close to grab top bonus!
        if flag_dist < 2.2 and on_ground and obs_dist > 1.5 and pit_dist > 2.0:
            logits[2] += 4.2
            jump_logit = max(jump_logit, 2.2)

        # 2. Stuck directly against a tall wall/pipe -> back off briefly for clean run-up jump
        if stuck and obs_h >= 2.3 and on_ground:
            logits[4] += 7.8
            logits[0] -= 2.5
            danger_raw = max(danger_raw, 1.8)

        # 3. Pit ahead -> MUST jump high right before the edge!
        pit_trigger = 1.65 + max(0.0, vx) * 0.85
        if pit_dist < pit_trigger:
            urgency = max(0.0, (pit_trigger - pit_dist) / max(0.4, pit_trigger))
            logits[2] += 6.8 + 2.0 * urgency
            logits[0] -= 3.0
            jump_logit = max(jump_logit, 4.0)
            danger_raw = max(danger_raw, 2.5 + 0.5 * min(1.0, pit_w / 3.0))
        elif pit_dist < 3.6:
            danger_raw = max(danger_raw, 1.1)

        # 4. Solid obstacle (Pipe or Staircase step) ahead
        obs_trigger = (1.85 if obs_h <= 1.6 else 2.55) + max(0.0, vx) * 0.55
        if obs_h > 0.35 and obs_dist < obs_trigger:
            if obs_h >= 2.2:
                logits[2] += 6.2
                jump_logit = max(jump_logit, 3.6)
                danger_raw = max(danger_raw, 2.0)
            else:
                logits[1] += 5.4
                logits[2] += 3.2
                jump_logit = max(jump_logit, 2.8)
                danger_raw = max(danger_raw, 1.4)
            logits[0] -= 2.2
        elif obs_h > 0.35 and obs_dist < 4.0:
            danger_raw = max(danger_raw, 0.9)

        # 5. Ground Enemy threat ahead (same level or close vertically)
        overhead_low = f[F_OVERHEAD_LOW] > 0.5
        enemy_same_band = enemy_dy > -0.65 and enemy_dy < 0.75
        base_enm_trig = (2.1 if enemy_approach > 0.5 else 1.7)
        if overhead_low:
            base_enm_trig -= 0.45  # Wait slightly closer under low ceiling to avoid brick bonk
        enemy_trigger = base_enm_trig + max(0.0, vx) * 0.45
        if enemy_same_band and enemy_dist < enemy_trigger:
            if not on_ground and vy > 0.15 and 0.35 < enemy_dist < 1.65:
                # Falling toward a second enemy right in front: hold back slightly to avoid face-collision!
                logits[3] += 6.2
                logits[4] += 3.0
                danger_raw = max(danger_raw, 2.7)
            else:
                if enemy_dist < 0.9 and on_ground and obs_dist < 2.2:
                    logits[2] += 6.6
                elif pit_dist < 4.0:
                    logits[2] += 6.4
                elif overhead_low:
                    logits[1] += 6.8
                else:
                    logits[1] += 5.9
                    logits[2] += 3.4
                logits[0] -= 2.8
                jump_logit = max(jump_logit, 3.8)
                danger_raw = max(danger_raw, 2.6 if enemy_dist < 1.3 else 2.0)
        elif enemy_same_band and enemy_dist < 4.5:
            danger_raw = max(danger_raw, 1.2)

        # 6. Airborne behavior: hold Jump High when rising over tall obstacle/pit, else guide safely
        if not on_ground:
            if vy < 0.0 and (pit_dist < 3.5 or (obs_h >= 2.0 and obs_dist < 3.0)):
                logits[2] += 4.8
                jump_logit = max(jump_logit, 2.0)
            elif vy > 0.2 and enemy_same_band and 0.45 < enemy_dist < 1.55:
                logits[3] += 5.2
                logits[0] -= 1.8
            elif vy > 0.15 and enemy_dist < 0.8 and enemy_dy > 0.05:
                # Lining up a clean stomp!
                logits[0] += 3.2
            else:
                logits[0] += 2.6
                logits[3] += 0.8

        action_probs = _softmax(logits)
        must_jump_prob = _sigmoid(jump_logit)

        # Soft ordinal distribution over 0..3 around danger_raw
        d_logits = [-((lvl - danger_raw) ** 2) * 2.8 for lvl in range(4)]
        danger_probs = _softmax(d_logits)
        return action_probs, must_jump_prob, danger_probs

    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        t0 = time.perf_counter()
        action_probs, must_jump_prob, danger_probs = self.evaluate_features(request.features)

        prob_map = {act: float(p) for act, p in zip(ACTION_CHOICES, action_probs)}
        best_idx = max(range(len(ACTION_CHOICES)), key=lambda i: action_probs[i])
        best_action = ACTION_CHOICES[best_idx]
        conf = float(action_probs[best_idx])

        score_val = sum(i * p for i, p in enumerate(danger_probs))
        score_legend = {str(i): lbl for i, lbl in enumerate(DANGER_LEVELS)}
        score_prob_map = {str(i): float(p) for i, p in enumerate(danger_probs)}
        score_conf = float(max(danger_probs))

        hazard_box = None
        if "primary_hazard" in request.detected_boxes:
            hazard_box = BoxAnswer(box=request.detected_boxes["primary_hazard"], label="primary_hazard")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SystemOneResponse(
            backend=self.name,
            model=self.model_name,
            action=ChoiceAnswer(choice=best_action, probabilities=prob_map, confidence=conf),
            must_jump=NoulAnswer(noul=float(must_jump_prob)),
            danger_level=ScoreAnswer(
                score=float(score_val),
                legend=score_legend,
                probabilities=score_prob_map,
                confidence=score_conf,
            ),
            hazard_box=hazard_box,
            latency_ms=latency_ms,
            input_tokens=max(1, len(request.state.split()) * 2),
        )
