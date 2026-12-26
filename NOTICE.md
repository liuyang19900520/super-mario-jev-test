# Copyright & Community Learning Notice

This project (`super-mario-jev-test`) is an independent, clean-room educational platformer and autonomous System One (Jev-protocol) decision-making benchmark created strictly for personal study, AI agent research, and open-source community learning.

## Clean-Room Implementation
- **Zero ROMs or Proprietary Game Data**: This repository does not include, download, or depend on any Nintendo ROM files, emulator BIOS images, extracted sprite sheets, tilemaps, or audio assets.
- **100% Procedural Original Assets**: All pixel graphics and visual elements in `src/super_mario_jev/game/sprites.py` are procedurally generated at runtime from original code-defined color grids.
- **Independent Physics & Level Geometry**: The Level 1-1 obstacle course (`src/super_mario_jev/game/level1.py`) is an original, clean-room platformer stage designed in the classic side-scrolling learning tradition (inspired by academic Mario AI learning benchmarks such as the Mario AI Framework / Infinite Mario educational lineage).
- **Local & Free AI Execution**: All System One decision backends (`local-neural`, `local-fast`, and optional local Ollama `/v1/systemone` models like `tev1:0.8b`) execute completely locally without requiring paid cloud APIs.

"Super Mario" is a registered trademark of Nintendo Co., Ltd. This project is not affiliated with, endorsed by, or sponsored by Nintendo Co., Ltd.
