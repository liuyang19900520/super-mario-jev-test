"""Tests verifying web/weights.json stays numerically faithful to system_one_mlp.npz."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from super_mario_jev.jev.local_neural import LocalNeuralBackend

ROOT = Path(__file__).resolve().parent.parent


def test_web_weights_json_exists_and_matches_python_mlp() -> None:
    json_path = ROOT / "web" / "weights.json"
    assert json_path.is_file(), "Run scripts/export_web_weights.py to generate web/weights.json"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["format"] == "super-mario-jev-mlp-v1"
    assert payload["architecture"]["input"] == 14
    assert payload["architecture"]["hidden1"] == 64
    assert payload["architecture"]["hidden2"] == 64

    weights = {
        k: np.asarray(payload["weights"][k], dtype=np.float32).reshape(payload["shapes"][k])
        for k in payload["shapes"]
    }

    py_backend = LocalNeuralBackend()
    assert py_backend.has_trained_weights

    def silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def softmax(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x)
        e = np.exp(z)
        return e / np.sum(e)

    rng = np.random.default_rng(7)
    for _ in range(100):
        feat = rng.uniform(0.0, 1.0, size=14).astype(np.float32)
        feat[1] = rng.uniform(-1.0, 1.0)
        feat[2] = rng.uniform(-1.0, 1.0)
        feat[8] = rng.uniform(-1.0, 1.0)

        p_act_ref, p_noul_ref, p_score_ref = py_backend.forward(feat.tolist())

        x_norm = (feat - weights["mean"]) / (weights["std"] + 1e-6)
        h1 = silu(x_norm @ weights["W1"] + weights["b1"])
        h2 = silu(h1 @ weights["W2"] + weights["b2"])
        p_act = softmax(h2 @ weights["W_act"] + weights["b_act"])
        p_noul = 1.0 / (1.0 + float(np.exp(-float(np.clip((h2 @ weights["W_noul"] + weights["b_noul"])[0], -20.0, 20.0)))))
        p_score = softmax(h2 @ weights["W_score"] + weights["b_score"])

        assert np.max(np.abs(p_act - p_act_ref)) < 5e-4
        assert abs(p_noul - p_noul_ref) < 5e-4
        assert np.max(np.abs(p_score - p_score_ref)) < 5e-4
        assert int(np.argmax(p_act)) == int(np.argmax(p_act_ref))
