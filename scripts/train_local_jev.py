"""Reproducible pure-NumPy trainer for the bundled local System One MLP (`weights/system_one_mlp.npz`).

Generates both live Level 1-1 gameplay states (Structured + Vision RGB trajectories)
and dense synthetic edge-case tactical states, then trains a compact 14 -> 64 -> 64
multi-head System One neural network with Adam (Choice KL + Noul BCE + Score KL).
Zero PyTorch required — runs in ~6 seconds on any CPU!
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pygame  # noqa: E402

from super_mario_jev.agent.controller import JevMarioController  # noqa: E402
from super_mario_jev.config import DT, RuntimeConfig  # noqa: E402
from super_mario_jev.game.engine import GameEngine, GameStatus  # noqa: E402
from super_mario_jev.game.renderer import GameRenderer  # noqa: E402
from super_mario_jev.jev.local_fast import LocalFastBackend  # noqa: E402
from super_mario_jev.jev.local_neural import LocalNeuralBackend, default_weights_path  # noqa: E402
from super_mario_jev.perception.vision import VisionPerception  # noqa: E402


def _collect_rollout_states(
    policy_backend,
    modes: tuple[str, ...] = ("structured", "vision"),
    intervals: tuple[int, ...] = (2, 3),
    repeat_factor: int = 3,
    seed: int = 42,
) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    xs: list[list[float]] = []
    pygame.init()
    try:
        for mode in modes:
            for interval in intervals:
                cfg = RuntimeConfig(backend="local-fast", mode=mode, headless=True, decision_interval_frames=interval)
                engine = GameEngine()
                renderer = GameRenderer()
                ctrl = JevMarioController(policy_backend, cfg)
                for _ in range(3600):
                    if engine.status in (GameStatus.WON, GameStatus.GAME_OVER):
                        break
                    gs = renderer.render_game_only(engine) if mode == "vision" else None
                    act = ctrl.decide_action(engine, game_surface=gs)
                    if ctrl.last_snapshot is not None:
                        base_f = list(ctrl.last_snapshot.features)
                        for _ in range(repeat_factor):
                            xs.append(base_f)
                        # Slight local state perturbation for robust generalization
                        noisy = list(base_f)
                        for idx in (1, 2, 3, 4, 5, 6, 7, 8, 12):
                            noisy[idx] = float(
                                np.clip(noisy[idx] + rng.normal(0.0, 0.025), -1.0 if idx in (1, 2, 8) else 0.0, 1.0)
                            )
                        xs.append(noisy)
                    engine.step(act, dt=DT)
    finally:
        pygame.quit()
    return xs


def _label_states(teacher: LocalFastBackend, xs: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(xs, dtype=np.float32)
    y_act = np.zeros((len(X), 5), dtype=np.float32)
    y_noul = np.zeros((len(X), 1), dtype=np.float32)
    y_score = np.zeros((len(X), 4), dtype=np.float32)
    for i, feat in enumerate(X):
        ap, nj, dp = teacher.evaluate_features(feat.tolist())
        y_act[i] = ap
        y_noul[i, 0] = nj
        y_score[i] = dp
    return X, y_act, y_noul, y_score


def collect_base_states(seed: int = 42) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    teacher = LocalFastBackend()
    xs = _collect_rollout_states(teacher, modes=("structured", "vision"), intervals=(2, 3), repeat_factor=4, seed=seed)

    # Dense synthetic state-space coverage (pits, tall pipes, tight enemies, low ceilings, stuck walls)
    for _ in range(16000):
        on_ground = float(rng.choice([0.0, 1.0], p=[0.32, 0.68]))
        vx = float(rng.uniform(-0.2, 1.0))
        vy = 0.0 if on_ground > 0.5 else float(rng.uniform(-0.95, 0.95))
        obs_d = float(rng.choice([rng.uniform(0.0, 0.35), rng.uniform(0.35, 1.0)], p=[0.55, 0.45]))
        obs_h = 0.0 if obs_d > 0.85 else float(rng.choice([0.0, rng.uniform(0.15, 0.35), rng.uniform(0.35, 0.85)], p=[0.25, 0.30, 0.45]))
        pit_d = float(rng.choice([rng.uniform(0.0, 0.30), rng.uniform(0.30, 1.0)], p=[0.40, 0.60]))
        pit_w = 0.0 if pit_d > 0.85 else float(rng.uniform(0.2, 0.8))
        enm_d = float(rng.choice([rng.uniform(0.0, 0.35), rng.uniform(0.35, 1.0)], p=[0.50, 0.50]))
        enm_dy = float(rng.uniform(-0.5, 0.5))
        enm_app = float(rng.choice([0.0, 0.3, 1.0], p=[0.2, 0.2, 0.6]))
        stuck = 1.0 if (on_ground > 0.5 and obs_d < 0.06 and obs_h > 0.38 and rng.random() < 0.6) else 0.0
        ov_low = float(rng.choice([0.0, 1.0], p=[0.7, 0.3]))
        flag_d = float(rng.choice([rng.uniform(0.0, 0.25), rng.uniform(0.25, 1.0)], p=[0.12, 0.88]))
        is_big = float(rng.choice([0.0, 1.0], p=[0.6, 0.4]))
        xs.append([on_ground, vx, vy, obs_d, obs_h, pit_d, pit_w, enm_d, enm_dy, enm_app, stuck, ov_low, flag_d, is_big])

    return xs


def train_mlp(
    X: np.ndarray,
    y_act: np.ndarray,
    y_noul: np.ndarray,
    y_score: np.ndarray,
    epochs: int = 85,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d_in = X.shape
    mean = X.mean(axis=0).astype(np.float32)
    std = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)
    Xn = (X - mean) / std

    h1, h2 = 64, 64
    params: dict[str, np.ndarray] = {
        "W1": (rng.normal(0, np.sqrt(2.0 / d_in), (d_in, h1))).astype(np.float32),
        "b1": np.zeros(h1, dtype=np.float32),
        "W2": (rng.normal(0, np.sqrt(2.0 / h1), (h1, h2))).astype(np.float32),
        "b2": np.zeros(h2, dtype=np.float32),
        "W_act": (rng.normal(0, np.sqrt(1.0 / h2), (h2, 5))).astype(np.float32),
        "b_act": np.zeros(5, dtype=np.float32),
        "W_noul": (rng.normal(0, np.sqrt(1.0 / h2), (h2, 1))).astype(np.float32),
        "b_noul": np.zeros(1, dtype=np.float32),
        "W_score": (rng.normal(0, np.sqrt(1.0 / h2), (h2, 4))).astype(np.float32),
        "b_score": np.zeros(4, dtype=np.float32),
    }

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(val) for k, val in params.items()}
    step = 0

    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def softmax(z: np.ndarray) -> np.ndarray:
        zm = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(zm)
        return e / np.sum(e, axis=1, keepdims=True)

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        cur_lr = lr * (0.5 * (1.0 + np.cos(np.pi * epoch / epochs)))
        cur_lr = max(cur_lr, 2e-4)

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = Xn[idx]
            ya = y_act[idx]
            yn = y_noul[idx]
            ys = y_score[idx]
            bs = float(len(idx))

            # Forward
            z1 = xb @ params["W1"] + params["b1"]
            s1 = sigmoid(z1)
            a1 = z1 * s1  # SiLU

            z2 = a1 @ params["W2"] + params["b2"]
            s2 = sigmoid(z2)
            a2 = z2 * s2

            p_act = softmax(a2 @ params["W_act"] + params["b_act"])
            p_noul = sigmoid(a2 @ params["W_noul"] + params["b_noul"])
            p_score = softmax(a2 @ params["W_score"] + params["b_score"])

            # Gradients (CE / BCE loss for all 3 System One heads)
            dz_act = (p_act - ya) / bs * 1.4
            dz_noul = (p_noul - yn) / bs * 0.9
            dz_score = (p_score - ys) / bs * 0.9

            grads: dict[str, np.ndarray] = {
                "W_act": a2.T @ dz_act,
                "b_act": dz_act.sum(axis=0),
                "W_noul": a2.T @ dz_noul,
                "b_noul": dz_noul.sum(axis=0),
                "W_score": a2.T @ dz_score,
                "b_score": dz_score.sum(axis=0),
            }

            da2 = dz_act @ params["W_act"].T + dz_noul @ params["W_noul"].T + dz_score @ params["W_score"].T
            dz2 = da2 * (s2 + z2 * s2 * (1.0 - s2))
            grads["W2"] = a1.T @ dz2
            grads["b2"] = dz2.sum(axis=0)

            da1 = dz2 @ params["W2"].T
            dz1 = da1 * (s1 + z1 * s1 * (1.0 - s1))
            grads["W1"] = xb.T @ dz1
            grads["b1"] = dz1.sum(axis=0)

            step += 1
            for k in params:
                g = grads[k] + (1e-5 * params[k] if k.startswith("W") else 0.0)
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                m_hat = m[k] / (1.0 - 0.9**step)
                v_hat = v[k] / (1.0 - 0.999**step)
                params[k] -= cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if epoch in (1, 20, 45, 70, epochs):
            z1 = Xn @ params["W1"] + params["b1"]
            a1 = z1 * sigmoid(z1)
            z2 = a1 @ params["W2"] + params["b2"]
            a2 = z2 * sigmoid(z2)
            pa = softmax(a2 @ params["W_act"] + params["b_act"])
            pn = sigmoid(a2 @ params["W_noul"] + params["b_noul"])
            ps = softmax(a2 @ params["W_score"] + params["b_score"])
            acc = float(np.mean(np.argmax(pa, axis=1) == np.argmax(y_act, axis=1)))
            noul_mae = float(np.mean(np.abs(pn - y_noul)))
            score_exp_pred = ps @ np.arange(4, dtype=np.float32)
            score_exp_true = y_score @ np.arange(4, dtype=np.float32)
            score_mae = float(np.mean(np.abs(score_exp_pred - score_exp_true)))
            print(
                f"Epoch {epoch:3d}/{epochs} | Choice Acc: {acc * 100:5.2f}% | "
                f"Noul MAE: {noul_mae:.4f} | Score MAE: {score_mae:.4f}"
            )

    params["mean"] = mean
    params["std"] = std
    return params


def main() -> None:
    teacher = LocalFastBackend()
    out = default_weights_path()
    out.parent.mkdir(parents=True, exist_ok=True)

    print("Round 0: Collecting teacher trajectories (Structured + Vision) and tactical states...")
    all_states = collect_base_states(seed=42)
    X, y_act, y_noul, y_score = _label_states(teacher, all_states)
    print(f"Base dataset size: {len(X)} samples")
    weights = train_mlp(X, y_act, y_noul, y_score, epochs=95, lr=3.5e-3, seed=42)
    np.savez_compressed(out, **weights)

    # DAgger rounds: run the trained MLP on-policy in BOTH Structured & Vision modes,
    # aggregate every visited state labeled by the teacher, and retrain!
    for dagger_round in (1, 2):
        student = LocalNeuralBackend(weights_path=out)
        print(f"\nDAgger Round {dagger_round}: Collecting on-policy MLP states (Structured + Vision)...")
        dagger_states = _collect_rollout_states(
            student,
            modes=("structured", "vision"),
            intervals=(2, 3),
            repeat_factor=6,
            seed=100 + dagger_round,
        )
        all_states.extend(dagger_states)
        X, y_act, y_noul, y_score = _label_states(teacher, all_states)
        print(f"Aggregated dataset size: {len(X)} samples")
        weights = train_mlp(X, y_act, y_noul, y_score, epochs=110, lr=3e-3, seed=42 + dagger_round)
        np.savez_compressed(out, **weights)

    size_kb = out.stat().st_size / 1024.0
    print(f"\nSaved DAgger-distilled System One MLP weights -> {out} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
