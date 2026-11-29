"""Puzzle model: grid size plus a list of cages.

The constructor is deliberately lenient (it never raises on a bad definition) because the
puzzle editor needs to hold half-finished puzzles. Use ``core.validator.validate_puzzle``
to check a definition before solving it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from models.cage import Cage, Cell

Grid = List[List[int]]


@dataclass
class Puzzle:
    size: int
    cages: List[Cage] = field(default_factory=list)
    name: str = ""
    # Optional known solution (set for generated / sample puzzles; verified by the tests).
    solution: Optional[Grid] = None

    @classmethod
    def from_tuples(cls, size: int, cages: Iterable[Tuple[str, int, Sequence[Cell]]], name: str = "",
                    solution: Optional[Grid] = None) -> "Puzzle":
        """Build a puzzle from ``(operation, target, cells)`` tuples (the format used by the
        original prototype's generator)."""
        return cls(size, [Cage(op, target, tuple(cells)) for op, target, cells in cages], name, solution)

    def cell_to_cage(self) -> Dict[Cell, int]:
        """Map each cell to the index of the first cage that contains it."""
        mapping: Dict[Cell, int] = {}
        for index, cage in enumerate(self.cages):
            for cell in cage.cells:
                mapping.setdefault(cell, index)
        return mapping

    def copy(self) -> "Puzzle":
        return Puzzle(self.size, list(self.cages), self.name, [list(r) for r in self.solution] if self.solution else None)

    def __str__(self) -> str:
        return f"Puzzle({self.name or 'unnamed'}, {self.size}x{self.size}, {len(self.cages)} cages)"
