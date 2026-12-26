"""Dual-mode perception: Structured Game State & Pure-RGB Framebuffer Vision (Jev Box)."""

from super_mario_jev.perception.structured import PerceptionSnapshot, extract_structured_perception
from super_mario_jev.perception.vision import VisionPerception

__all__ = ["PerceptionSnapshot", "VisionPerception", "extract_structured_perception"]
