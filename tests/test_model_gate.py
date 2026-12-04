"""The seal on the model: who may construct what a request is made of, which no import contract can see."""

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
    [("Told", "present"), ("Turn", "model_gate"), ("TurnRequest", "model_gate")],
    ids=["only the builder in present tells", "only the gate makes a turn", "only the gate makes a request"],
)
def test_only_its_owner_constructs(constructed, owner):
    assert constructors_of(constructed) == {owner}
