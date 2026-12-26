"""End-to-end headless Level 1-1 full clear tests in BOTH Structured & Vision Box modes."""

import pytest

from super_mario_jev.agent.runner import run_headless
from super_mario_jev.config import RuntimeConfig


@pytest.mark.parametrize("backend", ["local-fast", "local-neural"])
@pytest.mark.parametrize("mode", ["structured", "vision"])
def test_agent_clears_level1_end_to_end(backend: str, mode: str):
    cfg = RuntimeConfig(
        backend=backend,
        mode=mode,
        headless=True,
        decision_interval_frames=3,
        max_seconds=60.0,
    )
    res = run_headless(cfg)
    assert res.cleared, (
        f"Failed to clear Level 1 with backend={backend} mode={mode}: "
        f"status={res.status} progress={res.progress*100:.1f}% death={res.death_reason}"
    )
    assert res.progress >= 0.99
    assert res.score >= 1000
    assert res.total_calls > 30
