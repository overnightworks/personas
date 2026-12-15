"""The entry point's logging as a test runs it: the real configuration, its lines in a stream logline reads."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from logline.testing import LogStream

from personas.main import configure_logging

if TYPE_CHECKING:
    import pytest


class EntryStdout(LogStream):
    """What the entry point's handler writes to stdout, kept as the stream a test reads."""

    def write(self, text: str, /) -> int:
        self._append(text)
        return len(text)

    def flush(self) -> None:
        """Required of a stdout; every write is kept at once."""


def configure_logging_into(monkeypatch: pytest.MonkeyPatch) -> LogStream:
    """The entry point's logging at DEBUG, writing into the returned stream instead of the process's stdout."""
    stdout = EntryStdout()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setenv("LOG_LEVEL", "debug")
    configure_logging()
    return stdout
