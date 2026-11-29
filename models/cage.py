"""Cage model: a target number, an arithmetic operation and a set of cells.

Operations are stored as one of: "" (single cell), "+", "-", "×", "÷".
All arithmetic is done on integers; division uses exact integer divisibility
(``hi % lo == 0 and hi // lo == target``) so no floating-point tolerance is needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Dict, Optional, Sequence, Tuple

Cell = Tuple[int, int]

OPERATIONS = ("", "+", "-", "×", "÷")
_ALIASES = {"x": "×", "X": "×", "*": "×", "/": "÷", "−": "-", "–": "-", "∕": "÷"}


def normalize_operation(op: Any) -> str:
    """Map user-friendly aliases (x, *, /) to the canonical symbols.

    Unknown strings are returned unchanged (stripped) so the validator can report them
    instead of the constructor raising while a puzzle is still being edited.
    """
    text = "" if op is None else str(op).strip()
    return _ALIASES.get(text, text)


@dataclass(frozen=True)
class Cage:
    """One KenKen cage. ``cells`` are kept sorted row-major so cells[0] is the top-left cell."""

    operation: str
    target: int
    cells: Tuple[Cell, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "operation", normalize_operation(self.operation))
        object.__setattr__(self, "cells", tuple(sorted((int(r), int(c)) for r, c in self.cells)))
        object.__setattr__(self, "target", int(self.target))

    # ------------------------------------------------------------------ evaluation
    def is_satisfied(self, values: Sequence[int]) -> bool:
        """True iff ``values`` (one per cell, in ``self.cells`` order) hit the target exactly.

        Subtraction and division use the largest/smallest value, so cell order is irrelevant.
        """
        if len(values) != len(self.cells) or any(v <= 0 for v in values):
            return False
        op, target = self.operation, self.target
        if op == "":
            return len(values) == 1 and values[0] == target
        if op == "+":
            return sum(values) == target
        if op == "×":
            return prod(values) == target
        if op == "-":
            return len(values) == 2 and abs(values[0] - values[1]) == target
        if op == "÷":
            if len(values) != 2:
                return False
            hi, lo = max(values), min(values)
            return hi % lo == 0 and hi // lo == target
        return False

    def result(self, values: Sequence[int]) -> Optional[float]:
        """The number the cage operation produces for ``values`` (None if undefined).

        Unlike ``is_satisfied`` this returns a number even for a non-exact division
        (a float ratio); the fitness function uses it to measure distance to the target.
        """
        if len(values) != len(self.cells) or any(v <= 0 for v in values):
            return None
        op = self.operation
        if op == "":
            return values[0] if len(values) == 1 else None
        if op == "+":
            return sum(values)
        if op == "×":
            return prod(values)
        if op == "-":
            return abs(values[0] - values[1]) if len(values) == 2 else None
        if op == "÷":
            if len(values) != 2:
                return None
            hi, lo = max(values), min(values)
            return hi // lo if hi % lo == 0 else hi / lo
        return None

    # ------------------------------------------------------------------ geometry
    def is_connected(self) -> bool:
        """KenKen cages must be orthogonally connected."""
        if not self.cells:
            return False
        remaining = set(self.cells)
        stack = [self.cells[0]]
        remaining.discard(self.cells[0])
        while stack:
            r, c = stack.pop()
            for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if nb in remaining:
                    remaining.discard(nb)
                    stack.append(nb)
        return not remaining

    @property
    def label(self) -> str:
        """Text shown in the cage's top-left cell, e.g. '12×' or just '3' for a single cell."""
        return f"{self.target}{self.operation}"

    # ------------------------------------------------------------------ (de)serialisation
    def to_dict(self) -> Dict[str, Any]:
        return {"op": self.operation, "target": self.target, "cells": [list(c) for c in self.cells]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Cage":
        return cls(data.get("op", ""), data["target"], tuple(tuple(c) for c in data["cells"]))
