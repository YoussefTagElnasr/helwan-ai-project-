"""Formatting of measurements, the comparison table, and repeated-run experiments.

Every number comes from a real ``SolverResult``; metrics that do not apply to an algorithm
are shown as "N/A" and never invented.
"""
from __future__ import annotations

import dataclasses
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional

from algorithms import ALGORITHM_KEYS, make_solver
from models.puzzle import Puzzle
from models.solution import SolverResult

NA = "N/A"


def format_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return NA
    if seconds < 0.001:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"


def _fmt_int(value: Optional[int]) -> str:
    return NA if value is None else f"{value:,}"


def comparison_table(results: Mapping[str, Optional[SolverResult]]) -> List[List[str]]:
    """Rows ``[metric, backtracking, ga, ma]`` of the performance table.

    A missing result (algorithm not run yet) shows as '-'. For GA/MA the 'Explored Nodes'
    row is N/A because they do not search a tree; their comparable effort measure is
    'Fitness Evaluations'.
    """
    def cell(key: str, getter: Callable[[SolverResult], str]) -> str:
        res = results.get(key)
        return "-" if res is None else getter(res)

    rows = [
        ("Solution Found", lambda r: "Yes (verified)" if r.solved else "No"),
        ("Execution Time", lambda r: format_time(r.execution_time)),
        ("Explored Nodes", lambda r: _fmt_int(r.nodes)),
        ("Generations", lambda r: _fmt_int(r.generations)),
        ("Fitness Evaluations", lambda r: _fmt_int(r.fitness_evaluations)),
        ("Backtracks", lambda r: _fmt_int(r.backtracks)),
        ("Local Search Operations", lambda r: _fmt_int(r.local_search_ops)),
        ("Final Constraint Violations", lambda r: _fmt_int(r.violations)),
        ("Constraint Checks", lambda r: _fmt_int(r.constraint_checks)),
        ("Final Fitness (penalty)", lambda r: NA if r.best_fitness is None else f"{r.best_fitness:.3f}"),
        ("Stop Reason", lambda r: r.status.replace("_", " ")),
    ]
    return [[name] + [cell(k, getter) for k in ALGORITHM_KEYS] for name, getter in rows]


def run_repeated(puzzle: Puzzle, runs: int, base_params: Dict[str, Any], time_limit: Optional[float],
                 progress: Optional[Callable[[str], None]] = None,
                 stop_event: Optional[threading.Event] = None,
                 current_solver_setter: Optional[Callable[[Any], None]] = None) -> Dict[str, Dict[str, Any]]:
    """Run each algorithm repeatedly on the same puzzle and summarise success rate and mean cost.

    Backtracking is deterministic, so it runs once. GA and MA run ``runs`` times with seeds
    0..runs-1 (identical seeds for both) under the same time limit.
    """
    summary: Dict[str, Dict[str, Any]] = {}
    for key in ALGORITHM_KEYS:
        count = 1 if key == "bt" else runs
        results: List[SolverResult] = []
        for i in range(count):
            if stop_event is not None and stop_event.is_set():
                break
            params = None
            if key in ("ga", "ma"):
                params = dataclasses.replace(base_params[key], seed=i)
            solver = make_solver(key, puzzle, params, time_limit)
            if current_solver_setter:
                current_solver_setter(solver)
            if progress:
                progress(f"Repeated runs: {key.upper()} run {i + 1}/{count}")
            results.append(solver.solve())
        if results:
            solved = [r for r in results if r.solved]
            summary[key] = {
                "runs": len(results), "solved": len(solved),
                "success_rate": len(solved) / len(results),
                "mean_time": sum(r.execution_time for r in results) / len(results),
                "mean_generations": (sum(r.generations or 0 for r in results) / len(results)
                                     if results[0].generations is not None else None),
            }
    return summary
