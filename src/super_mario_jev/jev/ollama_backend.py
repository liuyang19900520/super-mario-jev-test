"""Real 100% free local Ollama `/v1/systemone` Jev-protocol client (e.g., tev1:0.8b / nimble).

Connects strictly to local Ollama (`http://localhost:11434/v1/systemone`) — zero cloud
API calls, zero API keys, zero billing. Includes a quantized tactical-state LRU cache
so repeated identical game situations reuse the local model's judgment instantaneously.
"""

from __future__ import annotations

import time
from collections import OrderedDict

import httpx

from super_mario_jev.jev.base import SystemOneBackend
from super_mario_jev.jev.schema import (
    ACTION_CHOICES,
    DANGER_LEVELS,
    BoxAnswer,
    ChoiceAnswer,
    NoulAnswer,
    ScoreAnswer,
    SystemOneRequest,
    SystemOneResponse,
)


class OllamaSystemOneBackend(SystemOneBackend):
    """Calls local Ollama v0.35+ `/v1/systemone` endpoint using open-weight decision models."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "tev1:0.8b",
        timeout: float = 8.0,
        cache_size: int = 256,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._cache: OrderedDict[str, SystemOneResponse] = OrderedDict()
        self._cache_size = cache_size

    def is_available(self) -> bool:
        try:
            r = self._client.get(f"{self.base_url}/api/tags", timeout=1.0)
            if r.status_code != 200:
                return False
            models = [m.get("name", "") for m in r.json().get("models", [])]
            target_base = self.model_name.split(":")[0]
            return any(m == self.model_name or m.startswith(f"{target_base}:") or m == target_base for m in models)
        except Exception:
            return False

    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        cache_key = request.cache_key or f"{request.mode}:{request.state}"
        if cache_key in self._cache:
            hit = self._cache[cache_key]
            self._cache.move_to_end(cache_key)
            hazard_box = None
            if "primary_hazard" in request.detected_boxes:
                hazard_box = BoxAnswer(box=request.detected_boxes["primary_hazard"], label="primary_hazard")
            return SystemOneResponse(
                backend=hit.backend,
                model=hit.model,
                action=hit.action,
                must_jump=hit.must_jump,
                danger_level=hit.danger_level,
                hazard_box=hazard_box,
                latency_ms=0.05,
                input_tokens=hit.input_tokens,
                cached=True,
                raw_answers=hit.raw_answers,
            )

        t0 = time.perf_counter()
        payload = request.to_http_payload(self.model_name)
        resp = self._client.post(f"{self.base_url}/v1/systemone", json=payload)
        resp.raise_for_status()
        data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        answers = data.get("answers", {})
        usage = data.get("usage", {})
        input_tokens = int(usage.get("input_tokens", 0))

        # Parse Choice primitive
        act_raw = answers.get("action", {})
        act_probs = {k: float(v) for k, v in act_raw.get("probabilities", {}).items()}
        for act in ACTION_CHOICES:
            act_probs.setdefault(act, 0.0)
        act_choice = str(act_raw.get("choice") or act_raw.get("answer") or "RUN_RIGHT")
        act_conf = float(act_raw.get("confidence", act_probs.get(act_choice, 0.0)))

        # Parse Noul primitive
        noul_raw = answers.get("must_jump", {})
        noul_val = float(noul_raw.get("noul", noul_raw.get("probability", 0.0)))

        # Parse Score primitive
        score_raw = answers.get("danger_level", {})
        score_val = float(score_raw.get("score", 0.0))
        score_legend = score_raw.get("legend") or {str(i): lbl for i, lbl in enumerate(DANGER_LEVELS)}
        score_probs = {str(k): float(v) for k, v in score_raw.get("probabilities", {}).items()}
        score_conf = float(score_raw.get("confidence", max(score_probs.values(), default=0.0)))

        hazard_box = None
        if "primary_hazard" in request.detected_boxes:
            hazard_box = BoxAnswer(box=request.detected_boxes["primary_hazard"], label="primary_hazard")

        parsed = SystemOneResponse(
            backend=self.name,
            model=str(data.get("model", self.model_name)),
            action=ChoiceAnswer(choice=act_choice, probabilities=act_probs, confidence=act_conf),
            must_jump=NoulAnswer(noul=noul_val),
            danger_level=ScoreAnswer(
                score=score_val,
                legend=score_legend,
                probabilities=score_probs,
                confidence=score_conf,
            ),
            hazard_box=hazard_box,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            cached=False,
            raw_answers=answers,
        )

        self._cache[cache_key] = parsed
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return parsed

    def close(self) -> None:
        self._client.close()
