---
trigger: always_on
---

# Super Mario Jev Test Workspace Rules

- Always run Python commands using the local virtual environment `.venv/bin/python` or `.venv/bin/pytest`.
- Before pushing any code or web changes to `main`, verify `.venv/bin/pytest -v` passes completely (including headless Level 1 clears in both `structured` and `vision` modes).
- Keep all assets strictly copyright-free (procedural or original). Never add external ROMs or proprietary Nintendo sprites/audio.
- Keep all default AI backends 100% local and free (zero required cloud API keys or paid endpoints).
- Legacy 2018 code lives exclusively on branch `archive/robotlife-blog-service`; do not merge it into `main`.
