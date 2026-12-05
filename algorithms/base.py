"""Stable interface for new RL algorithms and evaluation-only policies."""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path

class Controller(ABC):
    
    @abstractmethod
    def act(self, agent_id: str, observation, explore: bool) -> int:
        """Return the selected discrete action."""

    def observe(self, transitions: dict) -> None:
        """Optional training update called once after the *joint* environment step."""

    def end_episode(self) -> None:
        """Optional annealing or model updates."""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist reusable policy weights."""

    @abstractmethod
    def load(self, directory: Path) -> None:
        """Load reusable policy weights and validate their dimensions."""
