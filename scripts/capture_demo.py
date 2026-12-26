"""Captures high-resolution screenshots and an animated demo GIF of Level 1-1 clear."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from super_mario_jev.agent.runner import run_headless  # noqa: E402
from super_mario_jev.config import RuntimeConfig  # noqa: E402


def main() -> None:
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Capture Vision Mode screenshots + animated demo GIF (shows Jev Box overlays + HUD!)
    vis_cfg = RuntimeConfig(
        backend="local-neural",
        mode="vision",
        headless=True,
        show_vision_boxes=True,
        decision_interval_frames=3,
        max_seconds=60.0,
        screenshot_dir=str(assets_dir),
        record_gif=str(assets_dir / "demo_level1_vision.gif"),
    )
    vis_res = run_headless(vis_cfg)
    print(f"[capture] vision cleared={vis_res.cleared} score={vis_res.score} time={vis_res.elapsed_game_s:.2f}s")

    # 2. Capture Structured Mode milestone screenshots
    str_cfg = RuntimeConfig(
        backend="local-neural",
        mode="structured",
        headless=True,
        show_vision_boxes=True,
        decision_interval_frames=3,
        max_seconds=60.0,
        screenshot_dir=str(assets_dir),
    )
    str_res = run_headless(str_cfg)
    print(f"[capture] structured cleared={str_res.cleared} score={str_res.score} time={str_res.elapsed_game_s:.2f}s")


if __name__ == "__main__":
    main()
