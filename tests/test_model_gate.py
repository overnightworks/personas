"""The seal on the model: who may construct what a request and a tool answer are made of, which no import contract can
see.

The test finds constructors by the name a call uses, so it is a tripwire for cooperative agents: an alias, a ``replace``
or a module that builds the value another way passes it. The import contracts in ``pyproject.toml`` and strict
pyright's ``reportPrivateImportUsage`` are the boundary."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).parent.parent / "src" / "personas"


def constructors_of(name: str) -> set[str]:
    """The modules of the package that call ``name``, as a class by its name or through a module."""
    found: set[str] = set()
    for path in SOURCE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                if called == name:
                    found.add(path.stem)
    return found


@pytest.mark.parametrize(
    ("constructed", "owner"),
    [
        ("Told", "present"),
        ("ToolAnswer", "present"),
        ("Turn", "model_gate"),
        ("TurnRequest", "model_gate"),
        ("HandTool", "model_gate"),
        ("ToolOutcome", "model_gate"),
    ],
    ids=[
        "only the builder in present tells",
        "only the builders in present answer",
        "only the gate makes a turn",
        "only the gate makes a request",
        "only the gate makes a hand tool",
        "only the gate makes an outcome",
    ],
)
def test_only_its_owner_constructs(constructed, owner):
    assert constructors_of(constructed) == {owner}
