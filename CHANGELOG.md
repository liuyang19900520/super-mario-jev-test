# Changelog

All notable changes to **Super Mario Jev Test** are documented in this file.

## [1.0.0] - 2026-12-27

### Added
- **Clean-Room Pygame Level 1-1 Engine**: Complete side-scrolling platformer stage (`206 x 15` tiles) featuring original procedural pixel art (zero Nintendo ROMs or copyrighted sprites), variable-height jump physics, coin/mushroom `?` blocks, 4 escalating pipes, walker and shell enemies, 3 pits, pyramid staircases, flagpole height-bonus slide, and pixel castle victory sequence.
- **100% Free & Local Jev / System One Decision Architecture**:
  - `local-neural` (default): Bundled pure-NumPy 14→64→64 multi-head System One MLP (`weights/system_one_mlp.npz`, ~40 KB) outputting calibrated `Choice`, `Noul`, and `Score` distributions in `< 0.3 ms` with zero external services or API keys.
  - `ollama`: Native integration with local Ollama v0.35+ `/v1/systemone` endpoint supporting free open-weight System One decision models such as `tev1:0.8b`, `tev1`, and `nimble`, complete with tactical-state caching and non-blocking windowed background inference.
  - `local-fast`: Calibrated probabilistic System One reference baseline and teacher engine.
- **Dual Perception Modes (Hot-Swappable via `[M]`)**:
  - `structured`: Semantic spatial hazard extraction around hero.
  - `vision`: Pure RGB framebuffer pixel segmentation (zero game-memory reads) outputting normalized Jev `Box(top, bottom, left, right)` coordinates with live on-screen bounding-box overlays.
- **Live Desktop HUD & Controls**: Real-time `Choice` probability bars, `Noul` jump gauge, `Score` danger meter, latency & call counter, level progress bar, plus keyboard hotkeys for Auto/Manual toggle (`[A]`), mode switching (`[M]`), backend cycling (`[B]`), and vision box toggle (`[V]`).
- **Release & CI Packaging**: Modern `pyproject.toml` with `super-mario-jev` CLI entrypoint, reproducible trainer (`scripts/train_local_jev.py`), `pytest` verification suite, GitHub Actions CI, and tagged Release workflow.
- **Legacy Archive**: Previous 2018 repository contents safely archived on branch `archive/robotlife-blog-service`.
