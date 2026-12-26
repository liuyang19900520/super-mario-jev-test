"""Typed Jev / System One API schema matching /v1/systemone (TypeSafe Jev & Ollama v0.35+)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ACTION_CHOICES: tuple[str, ...] = (
    "RUN_RIGHT",
    "JUMP_SHORT",
    "JUMP_HIGH",
    "WAIT_HOLD",
    "BACK_OFF",
)

DANGER_LEVELS: tuple[str, ...] = (
    "Safe open path",
    "Obstacle approaching",
    "Immediate hazard jump now",
    "Critical imminent collision or pit",
)


@dataclass(slots=True)
class Box:
    """Normalized visual bounding box [0.0, 1.0], matching Jev 1.14 Box primitive."""

    top: float
    bottom: float
    left: float
    right: float

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def center_x(self) -> float:
        return (self.left + self.right) * 0.5

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) * 0.5

    def to_dict(self) -> dict[str, float]:
        return {
            "top": round(self.top, 4),
            "bottom": round(self.bottom, 4),
            "left": round(self.left, 4),
            "right": round(self.right, 4),
        }


@dataclass(slots=True)
class NoulAnswer:
    """Bernoulli Yes/No probability in [0.0, 1.0]."""

    noul: float
    type: str = "noul"


@dataclass(slots=True)
class ChoiceAnswer:
    """Discrete categorical selection with calibrated probabilities and confidence."""

    choice: str
    probabilities: dict[str, float]
    confidence: float
    type: str = "choice"


@dataclass(slots=True)
class ScoreAnswer:
    """Ordinal expectation score + per-level probability distribution."""

    score: float
    legend: dict[str, str]
    probabilities: dict[str, float]
    confidence: float
    type: str = "score"


@dataclass(slots=True)
class BoxAnswer:
    """Spatial visual localization answer returning a normalized Box."""

    box: Box
    label: str = ""
    type: str = "box"


@dataclass
class SystemOneRequest:
    """Standardized Jev / System One decision request payload."""

    state: str
    questions: dict[str, dict[str, Any]]
    features: list[float] = field(default_factory=list)
    cache_key: str = ""
    detected_boxes: dict[str, Box] = field(default_factory=dict)
    mode: str = "structured"  # structured | vision

    def to_http_payload(self, model: str) -> dict[str, Any]:
        return {
            "model": model,
            "state": self.state,
            "questions": self.questions,
        }


@dataclass
class SystemOneResponse:
    """Standardized Jev / System One response returned by all local backends."""

    backend: str
    model: str
    action: ChoiceAnswer
    must_jump: NoulAnswer
    danger_level: ScoreAnswer
    hazard_box: BoxAnswer | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    cached: bool = False
    raw_answers: dict[str, Any] = field(default_factory=dict)
