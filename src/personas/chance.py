"""The chance boundary: drawing at random, behind one narrow port, so the core never draws and a test scripts it."""

from __future__ import annotations

import secrets
from typing import Protocol


class Chance(Protocol):
    def unit(self) -> float:
        """A number drawn evenly from zero up to, never including, one."""
        ...


class SystemChance:
    def __init__(self) -> None:
        self._random = secrets.SystemRandom()

    def unit(self) -> float:
        return self._random.random()
