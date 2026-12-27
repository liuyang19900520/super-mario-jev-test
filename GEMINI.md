# Super Mario Jev Test — Project Instructions (Antigravity)

This repository (`super-mario-jev-test`) is a **100% free, 100% local, clean-room copyright-free** Level 1-1 platformer and autonomous **Jev / System One** decision-making experiment.

## Non-Negotiable Project Principles
1. **100% Local & Free**: Never introduce mandatory paid third-party cloud APIs or commit secrets/API keys. Default execution must always work offline and free (`local-neural` bundled MLP + optional local Ollama `/v1/systemone` models such as `tev1:0.8b`).
2. **Clean-Room Copyright Safety**: This is a public MIT-licensed educational repository. Never commit Nintendo ROMs, extracted sprite sheets, tilemaps, or copyrighted audio. All sprites must remain procedurally generated (`src/super_mario_jev/game/sprites.py`) or original CC0/MIT assets.
3. **Single Source of Truth**: Keep Python (`src/super_mario_jev/`) as the authoritative training, verification, and release core. Any Web experiment frontend (`web/`) should reuse the exact trained System One MLP weights exported from `src/super_mario_jev/weights/system_one_mlp.npz`.

## Architecture Quick Map
- `src/super_mario_jev/game/` — Clean-room 60Hz Pygame Level 1-1 engine (`level1.py`, `sprites.py`, `entities.py`, `engine.py`, `renderer.py`)
- `src/super_mario_jev/perception/` — Dual perception: `structured.py` (semantic state + 14 features) & `vision.py` (pure RGB framebuffer -> Jev `Box` localization, zero game-memory reads)
- `src/super_mario_jev/jev/` — Jev `/v1/systemone` schema (`Choice`, `Noul`, `Score`, `Box`) and local free backends (`local_neural.py`, `ollama_backend.py`, `local_fast.py`, `factory.py`)
- `src/super_mario_jev/agent/` — System One question builder (`questions.py`), 60Hz controller (`controller.py`), windowed & headless runners (`runner.py`)
- `scripts/train_local_jev.py` — Reproducible pure-NumPy 2-round DAgger MLP distillation trainer
- `scripts/capture_demo.py` — Headless milestone PNG & GIF demo recorder
- `tests/` — Pytest suite covering physics, Vision `Box` accuracy, Jev protocol/caching, and 4 end-to-end Level 1 full clears

## Common Commands (use `.venv`)
```bash
# Run full unit + end-to-end Level 1 clear tests
.venv/bin/pytest -v

# Launch desktop window (Structured or Pure-RGB Vision Box mode)
.venv/bin/super-mario-jev --mode vision

# Launch with local free Ollama tev1:0.8b
.venv/bin/super-mario-jev --backend ollama --ollama-model tev1:0.8b

# Retrain bundled 23.5 KB System One MLP weights via DAgger
.venv/bin/python scripts/train_local_jev.py

# Build release artifacts (wheel + sdist)
.venv/bin/python -m build --no-isolation
```

## Planned Next Milestone (Web Experiment)
- Export `weights/system_one_mlp.npz` -> compact JSON for browser `Float32Array` inference.
- Build zero-cost static HTML5 Canvas + pure-RGB `ImageData` Vision Box + live Jev JSON Inspector in `web/`.
- Deploy automatically to GitHub Pages (with optional BYO visitor local Ollama connection).
