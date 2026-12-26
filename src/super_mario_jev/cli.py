"""Command-line entrypoint for `super-mario-jev`."""

from __future__ import annotations

import argparse
import sys

from super_mario_jev import __version__
from super_mario_jev.agent.runner import run_headless, run_windowed
from super_mario_jev.config import RuntimeConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="super-mario-jev",
        description="Clean-room Pygame Level 1-1 piloted by free local Jev / System One decision models.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "--backend",
        choices=["auto", "local-neural", "local-fast", "ollama"],
        default="auto",
        help="Local System One backend (default: auto -> local-neural MLP; press [B] to cycle to Ollama tev1:0.8b).",
    )
    p.add_argument(
        "--mode",
        choices=["structured", "vision"],
        default="structured",
        help="Perception input mode: structured state or pure-RGB framebuffer vision with Jev Boxes.",
    )
    p.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Local Ollama base URL for /v1/systemone (default: http://localhost:11434).",
    )
    p.add_argument(
        "--ollama-model",
        default="tev1:0.8b",
        help="Local Ollama System One model tag (default: tev1:0.8b).",
    )
    p.add_argument(
        "--manual",
        action="store_true",
        help="Start in manual keyboard play mode instead of auto-pilot (press [A] anytime to toggle).",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a desktop window and print Level 1 benchmark summary.",
    )
    p.add_argument(
        "--sync",
        action="store_true",
        help="Wait synchronously for every System One backend call before stepping physics.",
    )
    p.add_argument(
        "--decision-interval",
        type=int,
        default=3,
        help="Physics frames between System One queries (default: 3 -> 20Hz decisions at 60 FPS).",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=90.0,
        help="Max in-game seconds for headless benchmark runs (default: 90).",
    )
    p.add_argument(
        "--hide-boxes",
        action="store_true",
        help="Hide Jev Box bounding-box overlays on the game canvas.",
    )
    p.add_argument(
        "--record-gif",
        default=None,
        help="Optional output path to save a headless demo GIF.",
    )
    p.add_argument(
        "--screenshot-dir",
        default=None,
        help="Optional directory to save milestone screenshots during headless runs.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = RuntimeConfig(
        backend=args.backend,
        mode=args.mode,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        ollama_timeout=15.0 if args.sync or args.headless else 5.0,
        auto_play=not args.manual,
        show_vision_boxes=not args.hide_boxes,
        headless=args.headless,
        sync_decisions=args.sync,
        decision_interval_frames=max(1, args.decision_interval),
        max_seconds=args.max_seconds,
        record_gif=args.record_gif,
        screenshot_dir=args.screenshot_dir,
    )

    result = run_headless(config) if config.headless else run_windowed(config)

    print(
        f"[super-mario-jev] status={result.status} cleared={result.cleared} "
        f"backend={result.backend}({result.model}) mode={result.mode} "
        f"progress={result.progress * 100:.1f}% score={result.score} coins={result.coins} "
        f"stomps={result.enemies_stomped} time={result.elapsed_game_s:.2f}s "
        f"calls={result.total_calls} (cache_hits={result.cache_hits}) "
        f"avg_latency={result.avg_latency_ms:.2f}ms"
        + (f" death={result.death_reason}" if result.death_reason else "")
    )
    return 0 if (result.cleared or not config.headless) else 1


if __name__ == "__main__":
    sys.exit(main())
