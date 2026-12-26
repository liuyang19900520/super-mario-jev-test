"""Tests for Jev / System One typed primitives and local backends."""

import httpx

from super_mario_jev.agent.questions import SYSTEM_ONE_QUESTIONS
from super_mario_jev.jev.local_fast import LocalFastBackend
from super_mario_jev.jev.local_neural import LocalNeuralBackend
from super_mario_jev.jev.ollama_backend import OllamaSystemOneBackend
from super_mario_jev.jev.schema import ACTION_CHOICES, Box, SystemOneRequest


def _sample_request(features: list[float], state: str = "CLEAR_PATH ahead.") -> SystemOneRequest:
    return SystemOneRequest(
        state=state,
        questions=SYSTEM_ONE_QUESTIONS,
        features=features,
        cache_key=state,
        detected_boxes={"primary_hazard": Box(0.5, 0.8, 0.4, 0.5)},
    )


def test_local_fast_returns_calibrated_system_one_primitives():
    backend = LocalFastBackend()
    # Clear ground path -> RUN_RIGHT
    req_clear = _sample_request([1, 0.8, 0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0, 0, 1.0, 0])
    resp = backend.decide(req_clear)
    assert resp.action.choice == "RUN_RIGHT"
    assert abs(sum(resp.action.probabilities.values()) - 1.0) < 1e-5
    assert 0.0 <= resp.must_jump.noul <= 1.0
    assert 0.0 <= resp.danger_level.score <= 3.0
    assert resp.hazard_box is not None

    # Pit directly ahead -> JUMP_HIGH
    req_pit = _sample_request([1, 0.8, 0, 1.0, 0.0, 0.08, 0.6, 1.0, 0.0, 0.0, 0, 0, 1.0, 0])
    resp_pit = backend.decide(req_pit)
    assert resp_pit.action.choice == "JUMP_HIGH"
    assert resp_pit.must_jump.noul > 0.7
    assert resp_pit.danger_level.score > 1.8


def test_local_neural_loads_bundled_weights_and_runs_fast():
    backend = LocalNeuralBackend()
    assert backend.has_trained_weights, "Bundled system_one_mlp.npz must exist for release"
    req_pipe = _sample_request([1, 0.7, 0, 0.14, 0.65, 1.0, 0.0, 1.0, 0.0, 0.0, 0, 0, 1.0, 0])
    resp = backend.decide(req_pipe)
    assert resp.action.choice in ACTION_CHOICES
    assert resp.action.choice == "JUMP_HIGH"
    assert resp.must_jump.noul > 0.6
    assert resp.latency_ms < 25.0


def test_ollama_backend_parses_v1_systemone_response_and_caches():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.url.path == "/v1/systemone"
        return httpx.Response(
            200,
            json={
                "model": "tev1:0.8b",
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "JUMP_HIGH",
                        "probabilities": {
                            "RUN_RIGHT": 0.05,
                            "JUMP_SHORT": 0.10,
                            "JUMP_HIGH": 0.82,
                            "WAIT_HOLD": 0.02,
                            "BACK_OFF": 0.01,
                        },
                        "confidence": 0.82,
                    },
                    "must_jump": {"type": "noul", "noul": 0.91},
                    "danger_level": {
                        "type": "score",
                        "score": 2.4,
                        "legend": {"0": "Safe", "1": "Approach", "2": "Hazard", "3": "Critical"},
                        "probabilities": {"0": 0.0, "1": 0.1, "2": 0.4, "3": 0.5},
                        "confidence": 0.5,
                    },
                },
                "usage": {"input_tokens": 180, "output_tokens": 0},
            },
        )

    backend = OllamaSystemOneBackend(model="tev1:0.8b")
    backend._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        req = _sample_request([1] + [0.0] * 13, state="PIPE_AHEAD")
        r1 = backend.decide(req)
        r2 = backend.decide(req)
        assert call_count == 1
        assert r1.action.choice == "JUMP_HIGH"
        assert r1.must_jump.noul == 0.91
        assert r1.danger_level.score == 2.4
        assert not r1.cached
        assert r2.cached
    finally:
        backend.close()
