"""Export the trained System One MLP weights (`system_one_mlp.npz`) to compact web JSON.

Single Source of Truth: Python trains `src/super_mario_jev/weights/system_one_mlp.npz`
via DAgger distillation, and this script exports the exact same weights into
`web/weights.json` for zero-dependency browser `Float32Array` inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from super_mario_jev.jev.local_neural import LocalNeuralBackend, default_weights_path  # noqa: E402
from super_mario_jev.jev.schema import ACTION_CHOICES, DANGER_LEVELS  # noqa: E402

TENSOR_KEYS = (
    "mean",
    "std",
    "W1",
    "b1",
    "W2",
    "b2",
    "W_act",
    "b_act",
    "W_noul",
    "b_noul",
    "W_score",
    "b_score",
)


def export_weights(
    npz_path: Path | None = None,
    out_path: Path | None = None,
    decimals: int = 5,
) -> dict:
    src = npz_path or default_weights_path()
    dst = out_path or (ROOT / "web" / "weights.json")
    if not src.is_file():
        raise FileNotFoundError(f"Trained weights not found: {src}")

    data = np.load(src)
    shapes: dict[str, list[int]] = {}
    weights: dict[str, list[float]] = {}
    total_params = 0

    for key in TENSOR_KEYS:
        arr = data[key].astype(np.float32)
        shapes[key] = list(arr.shape)
        total_params += int(arr.size)
        rounded = np.round(arr.astype(np.float64), decimals=decimals)
        # Convert -0.0 to 0.0 for cleaner compact JSON
        rounded = np.where(rounded == 0.0, 0.0, rounded)
        weights[key] = [float(v) for v in rounded.ravel().tolist()]

    payload = {
        "format": "super-mario-jev-mlp-v1",
        "model": "system-one-mlp-64x64",
        "source": "src/super_mario_jev/weights/system_one_mlp.npz",
        "decimals": decimals,
        "total_params": total_params,
        "architecture": {
            "input": 14,
            "hidden1": 64,
            "hidden2": 64,
            "activation": "silu",
            "heads": {
                "action": len(ACTION_CHOICES),
                "must_jump": 1,
                "danger_level": len(DANGER_LEVELS),
            },
        },
        "action_choices": list(ACTION_CHOICES),
        "danger_levels": list(DANGER_LEVELS),
        "shapes": shapes,
        "weights": weights,
    }

    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    dst.write_text(text, encoding="utf-8")

    # Verify numerical fidelity against Python LocalNeuralBackend
    verify_fidelity(src, payload)

    size_kb = dst.stat().st_size / 1024.0
    print(f"Exported {total_params:,} MLP parameters -> {dst} ({size_kb:.1f} KB, decimals={decimals})")
    return payload


def verify_fidelity(npz_path: Path, exported: dict, n_samples: int = 500) -> None:
    backend = LocalNeuralBackend(weights_path=npz_path)
    w = {
        k: np.asarray(exported["weights"][k], dtype=np.float32).reshape(exported["shapes"][k])
        for k in TENSOR_KEYS
    }

    def silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def softmax(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x)
        e = np.exp(z)
        return e / np.sum(e)

    rng = np.random.default_rng(12345)
    max_act_err = 0.0
    max_noul_err = 0.0
    max_score_err = 0.0
    mismatches = 0

    for _ in range(n_samples):
        feat = rng.uniform(0.0, 1.0, size=14).astype(np.float32)
        feat[1] = rng.uniform(-1.0, 1.0)
        feat[2] = rng.uniform(-1.0, 1.0)
        feat[8] = rng.uniform(-1.0, 1.0)

        p_act_ref, p_noul_ref, p_score_ref = backend.forward(feat.tolist())

        x_norm = (feat - w["mean"]) / (w["std"] + 1e-6)
        h1 = silu(x_norm @ w["W1"] + w["b1"])
        h2 = silu(h1 @ w["W2"] + w["b2"])
        p_act = softmax(h2 @ w["W_act"] + w["b_act"])
        p_noul = 1.0 / (1.0 + float(np.exp(-float(np.clip((h2 @ w["W_noul"] + w["b_noul"])[0], -20.0, 20.0)))))
        p_score = softmax(h2 @ w["W_score"] + w["b_score"])

        max_act_err = max(max_act_err, float(np.max(np.abs(p_act - p_act_ref))))
        max_noul_err = max(max_noul_err, abs(p_noul - p_noul_ref))
        max_score_err = max(max_score_err, float(np.max(np.abs(p_score - p_score_ref))))
        if int(np.argmax(p_act)) != int(np.argmax(p_act_ref)):
            mismatches += 1

    print(
        f"Fidelity check ({n_samples} states): "
        f"max_act_err={max_act_err:.2e}, max_noul_err={max_noul_err:.2e}, "
        f"max_score_err={max_score_err:.2e}, argmax_mismatches={mismatches}"
    )
    if max(max_act_err, max_noul_err, max_score_err) > 5e-4:
        raise RuntimeError("Exported web weights diverged beyond tolerance!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export System One MLP weights to web JSON.")
    parser.add_argument("--input", type=Path, default=None, help="Input .npz path")
    parser.add_argument("--output", type=Path, default=None, help="Output .json path")
    parser.add_argument("--decimals", type=int, default=5, help="Decimal rounding precision")
    args = parser.parse_args()
    export_weights(npz_path=args.input, out_path=args.output, decimals=args.decimals)


if __name__ == "__main__":
    main()
