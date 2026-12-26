"""Constructs typed Jev / System One requests (`Choice`, `Noul`, `Score`) from perception."""

from __future__ import annotations

from typing import Any

from super_mario_jev.jev.schema import DANGER_LEVELS, SystemOneRequest
from super_mario_jev.perception.structured import PerceptionSnapshot

SYSTEM_ONE_QUESTIONS: dict[str, dict[str, Any]] = {
    "action": {
        "type": "choice",
        "instructions": "Pick the best immediate platformer control action matching the state.",
        "criteria": {
            "RUN_RIGHT": "CLEAR_PATH ahead on ground: sprint right safely with no immediate obstacle, pit, or enemy.",
            "JUMP_SHORT": "ENEMY or LOW_STEP directly ahead: short hop to stomp/clear enemy or climb 1-tile step.",
            "JUMP_HIGH": "OPEN_PIT_GAP, TALL_PIPE_OR_STAIR, FINISH_FLAGPOLE, or AIRBORNE_RISING over hazard: full high jump right now.",
            "WAIT_HOLD": "AIRBORNE_GLIDING with clear landing ahead: hold current jump arc without starting a new maneuver.",
            "BACK_OFF": "BLOCKED_AGAINST_TALL_WALL with zero speed: step left briefly to gain run-up distance.",
        },
    },
    "must_jump": {
        "type": "noul",
        "instructions": "Must the hero jump immediately due to OPEN_PIT_GAP, TALL_PIPE_OR_STAIR, LOW_STEP, or ENEMY directly ahead?",
    },
    "danger_level": {
        "type": "score",
        "instructions": "Rate immediate collision or pit-fall danger.",
        "criteria": list(DANGER_LEVELS),
    },
}


def build_system_one_request(snapshot: PerceptionSnapshot) -> SystemOneRequest:
    return SystemOneRequest(
        state=snapshot.state_text,
        questions=SYSTEM_ONE_QUESTIONS,
        features=snapshot.features,
        cache_key=snapshot.cache_key,
        detected_boxes=snapshot.detected_boxes,
        mode=snapshot.mode,
    )
