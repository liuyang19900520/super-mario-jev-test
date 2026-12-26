"""Backend manager supporting zero-config auto-selection and live hotkey switching."""

from __future__ import annotations

from super_mario_jev.config import RuntimeConfig
from super_mario_jev.jev.base import SystemOneBackend
from super_mario_jev.jev.local_fast import LocalFastBackend
from super_mario_jev.jev.local_neural import LocalNeuralBackend
from super_mario_jev.jev.ollama_backend import OllamaSystemOneBackend


class BackendManager:
    """Manages local free System One backends (`local-neural`, `local-fast`, `ollama`)."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._backends: list[SystemOneBackend] = []
        self._index: int = 0

        neural = LocalNeuralBackend()
        fast = LocalFastBackend()
        ollama = OllamaSystemOneBackend(
            base_url=config.ollama_url,
            model=config.ollama_model,
            timeout=config.ollama_timeout,
        )

        ollama_ready = ollama.is_available()

        if config.backend == "ollama":
            self._backends = [ollama, neural, fast]
            self._index = 0
        elif config.backend == "local-fast":
            self._backends = [fast, neural] + ([ollama] if ollama_ready else [])
            self._index = 0
        elif config.backend == "local-neural":
            self._backends = [neural, fast] + ([ollama] if ollama_ready else [])
            self._index = 0
        else:
            # "auto": prioritize zero-latency bundled local-neural MLP for smooth 60 FPS,
            # while making live Ollama `tev1:0.8b` one keypress (`B`) away if running!
            self._backends = [neural, fast]
            if ollama_ready:
                self._backends.append(ollama)
            self._index = 0

        self.ollama_available = ollama_ready

    @property
    def current(self) -> SystemOneBackend:
        return self._backends[self._index]

    def cycle(self) -> SystemOneBackend:
        self._index = (self._index + 1) % len(self._backends)
        return self.current

    def available_names(self) -> list[str]:
        return [b.name for b in self._backends]

    def close(self) -> None:
        for b in self._backends:
            b.close()
