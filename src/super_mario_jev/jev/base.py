"""Abstract protocol for all local System One (Jev-compatible) backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from super_mario_jev.jev.schema import SystemOneRequest, SystemOneResponse


class SystemOneBackend(ABC):
    """Unified interface for Ollama /v1/systemone, local-neural MLP, and local-fast."""

    name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        """Evaluate typed System One questions (Choice, Noul, Score, Box) for a state."""

    def is_available(self) -> bool:
        return True

    def close(self) -> None:
        return None
