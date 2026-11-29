"""Data classes describing what a solver reports: live events and the final result."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from models.cage import Cell

Grid = List[List[int]]


@dataclass
class SolverEvent:
    """A progress notification sent from a solver (possibly running in a worker thread).

    kind: "start" | "assign" | "backtrack" | "generation" | "finished"
    """

    kind: str
    grid: Optional[Grid] = None          # snapshot (a copy) of the grid to display
    cell: Optional[Cell] = None          # cell being assigned / undone (backtracking)
    value: Optional[int] = None
    generation: int = 0
    fitness: Optional[float] = None
    message: str = ""
    stats: Dict[str, Any] = field(default_factory=dict)   # live counters for the status panel


@dataclass
class SolverResult:
    """Measured outcome of one solver run. ``None`` means "not applicable to this algorithm"."""

    algorithm: str
    solved: bool                         # True ONLY if the full KenKen validator accepted the grid
    grid: Optional[Grid]                 # solution, or best candidate found
    violations: Optional[int]            # final constraint violations of ``grid``
    execution_time: float                # seconds, excluding animation delays and pauses
    status: str                          # solved | no_solution | max_generations | time_limit | stopped
    nodes: Optional[int] = None
    backtracks: Optional[int] = None
    constraint_checks: Optional[int] = None
    generations: Optional[int] = None
    fitness_evaluations: Optional[int] = None
    local_search_ops: Optional[int] = None
    best_fitness: Optional[float] = None
    history: List[float] = field(default_factory=list)   # best fitness per generation
    extra: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
