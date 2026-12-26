"""Built-in 100% free, zero-dependency Pure-NumPy System One Neural Network (Multi-Head MLP).

Architecture:
    Input (14 normalized perception features from Structured OR pure-RGB Vision Box mode)
      -> Linear(14, 64) + LayerNorm/SiLU
      -> Linear(64, 64) + SiLU
      -> 3 parallel Jev System One heads in a single forward pass:
           1. Choice head  -> Softmax(5 actions)
           2. Noul head    -> Sigmoid(must_jump probability)
           3. Score head   -> Softmax(4 ordinal danger levels) -> weighted expectation

Weights (~40 KB) are bundled right inside the Python wheel (`weights/system_one_mlp.npz`)
so released installations work offline immediately at <0.3 ms latency on any CPU.
"""

from __future__ import annotations

import time
from importlib import resources
from pathlib import Path

import numpy as np

from super_mario_jev.jev.base import SystemOneBackend
from super_mario_jev.jev.local_fast import LocalFastBackend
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


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def _sigmoid_np(x: float) -> float:
    v = float(np.clip(x, -20.0, 20.0))
    return 1.0 / (1.0 + float(np.exp(-v)))


def default_weights_path() -> Path:
    return Path(__file__).resolve().parent.parent / "weights" / "system_one_mlp.npz"


class LocalNeuralBackend(SystemOneBackend):
    """Pure-NumPy Multi-Head System One Neural Model (~40KB bundled weights, <0.3ms CPU)."""

    name = "local-neural"
    model_name = "system-one-mlp-64x64"

    def __init__(self, weights_path: Path | None = None) -> None:
        self._weights: dict[str, np.ndarray] | None = None
        self._fallback = LocalFastBackend()
        self._load_weights(weights_path)

    def _load_weights(self, custom_path: Path | None) -> None:
        candidates: list[Path] = []
        if custom_path is not None:
            candidates.append(custom_path)
        candidates.append(default_weights_path())

        for path in candidates:
            if path.is_file():
                data = np.load(path)
                self._weights = {k: data[k].astype(np.float32) for k in data.files}
                return

        # Fallback: load via importlib.resources when installed from wheel
        try:
            pkg_file = resources.files("super_mario_jev").joinpath("weights/system_one_mlp.npz")
            if pkg_file.is_file():
                with resources.as_file(pkg_file) as fp:
                    data = np.load(fp)
                    self._weights = {k: data[k].astype(np.float32) for k in data.files}
        except Exception:
            self._weights = None

    @property
    def has_trained_weights(self) -> bool:
        return self._weights is not None

    def forward(self, features: list[float]) -> tuple[np.ndarray, float, np.ndarray]:
        assert self._weights is not None
        x = np.asarray(features[:14], dtype=np.float32)
        if x.shape[0] < 14:
            x = np.pad(x, (0, 14 - x.shape[0]))
        w = self._weights
        x_norm = (x - w["mean"]) / (w["std"] + 1e-6)
        h1 = _silu(x_norm @ w["W1"] + w["b1"])
        h2 = _silu(h1 @ w["W2"] + w["b2"])

        action_probs = _softmax_np(h2 @ w["W_act"] + w["b_act"])
        must_jump_prob = _sigmoid_np(float((h2 @ w["W_noul"] + w["b_noul"])[0]))
        danger_probs = _softmax_np(h2 @ w["W_score"] + w["b_score"])
        return action_probs, must_jump_prob, danger_probs

    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        if self._weights is None:
            resp = self._fallback.decide(request)
            resp.backend = self.name
            resp.model = f"{self.model_name} (untrained-fallback)"
            return resp

        t0 = time.perf_counter()
        action_probs, must_jump_prob, danger_probs = self.forward(request.features)

        prob_map = {act: float(p) for act, p in zip(ACTION_CHOICES, action_probs)}
        best_idx = int(np.argmax(action_probs))
        best_action = ACTION_CHOICES[best_idx]
        conf = float(action_probs[best_idx])

        score_val = float(sum(i * float(p) for i, p in enumerate(danger_probs)))
        score_legend = {str(i): lbl for i, lbl in enumerate(DANGER_LEVELS)}
        score_prob_map = {str(i): float(p) for i, p in enumerate(danger_probs)}
        score_conf = float(np.max(danger_probs))

        hazard_box = None
        if "primary_hazard" in request.detected_boxes:
            hazard_box = BoxAnswer(box=request.detected_boxes["primary_hazard"], label="primary_hazard")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SystemOneResponse(
            backend=self.name,
            model=self.model_name,
            action=ChoiceAnswer(choice=best_action, probabilities=prob_map, confidence=conf),
            must_jump=NoulAnswer(noul=must_jump_prob),
            danger_level=ScoreAnswer(
                score=score_val,
                legend=score_legend,
                probabilities=score_prob_map,
                confidence=score_conf,
            ),
            hazard_box=hazard_box,
            latency_ms=latency_ms,
            input_tokens=max(1, len(request.state.split()) * 2),
        )
