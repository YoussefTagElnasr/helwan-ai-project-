"""Common machinery for all three solvers: timing, pause/resume/stop, events and result building.

Algorithms are completely independent of the GUI. A GUI (or test) may pass a ``callback``
that receives ``SolverEvent`` objects; it is invoked from the solver's own thread, so a GUI
callback must only put the event on a queue (never touch Tkinter widgets directly).
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Callable, List, Optional

from core.validator import count_violations, is_valid_solution
from models.puzzle import Puzzle
from models.solution import SolverEvent, SolverResult
from utils.helpers import Grid, copy_grid

EventCallback = Callable[[SolverEvent], None]


class SolverStopped(Exception):
    """Raised inside ``_checkpoint`` to unwind a run (user stop or time limit)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason          # "stopped" | "time_limit"


class BaseSolver(ABC):
    name = "Solver"

    def __init__(self, puzzle: Puzzle, time_limit: Optional[float] = None,
                 callback: Optional[EventCallback] = None, step_delay: float = 0.0) -> None:
        self.puzzle = puzzle
        self.time_limit = time_limit            # seconds of *compute* time (None = unlimited)
        self.callback = callback
        self.step_delay = step_delay            # artificial delay per emitted step (animation)
        self._stop_flag = threading.Event()
        self._run_flag = threading.Event()
        self._run_flag.set()                    # set = running, cleared = paused
        self._start = 0.0
        self._excluded = 0.0                    # time spent paused / sleeping for animation
        # Metrics (None = not applicable to the algorithm; subclasses set the ones they use).
        self.nodes: Optional[int] = None
        self.backtracks: Optional[int] = None
        self.constraint_checks: Optional[int] = None
        self.generations: Optional[int] = None
        self.fitness_evaluations: Optional[int] = None
        self.local_search_ops: Optional[int] = None
        self.best_fitness: Optional[float] = None
        self.history: List[float] = []
        self.extra: dict = {}
        self.best_grid: Optional[Grid] = None
        self.finish_status = "stopped"

    # ------------------------------------------------------------------ control (thread-safe)
    def stop(self) -> None:
        self._stop_flag.set()
        self._run_flag.set()                    # wake a paused solver so it can exit

    def pause(self) -> None:
        self._run_flag.clear()

    def resume(self) -> None:
        self._run_flag.set()

    @property
    def paused(self) -> bool:
        return not self._run_flag.is_set()

    # ------------------------------------------------------------------ helpers for subclasses
    def elapsed(self) -> float:
        """Compute time so far: wall-clock minus pauses and animation sleeps."""
        return time.perf_counter() - self._start - self._excluded

    def _checkpoint(self) -> None:
        """Call regularly: honours Stop, Pause and the time limit."""
        if self._stop_flag.is_set():
            raise SolverStopped("stopped")
        if not self._run_flag.is_set():
            began = time.perf_counter()
            while not self._run_flag.wait(0.05):
                pass
            self._excluded += time.perf_counter() - began
            if self._stop_flag.is_set():
                raise SolverStopped("stopped")
        if self.time_limit is not None and self.elapsed() > self.time_limit:
            raise SolverStopped("time_limit")

    @property
    def wants_events(self) -> bool:
        return self.callback is not None

    def _emit(self, kind: str, **fields) -> None:
        """Send a progress event (no-op without a callback) and apply the animation delay."""
        if self.callback is None:
            return
        fields.setdefault("stats", self.live_stats())
        self.callback(SolverEvent(kind=kind, **fields))
        if self.step_delay > 0:
            began = time.perf_counter()
            time.sleep(self.step_delay)
            self._excluded += time.perf_counter() - began

    def live_stats(self) -> dict:
        return {
            "elapsed": self.elapsed(), "nodes": self.nodes, "backtracks": self.backtracks,
            "constraint_checks": self.constraint_checks, "generations": self.generations,
            "fitness_evaluations": self.fitness_evaluations, "local_search_ops": self.local_search_ops,
            "best_fitness": self.best_fitness,
        }

    # ------------------------------------------------------------------ template method
    @abstractmethod
    def _run(self) -> Optional[Grid]:
        """Run the algorithm; return the grid found (or the best candidate) and set
        ``self.finish_status`` when finishing normally."""

    def solve(self) -> SolverResult:
        """Run the algorithm and return measured results. Never raises on stop/time-out."""
        self._start = time.perf_counter()
        self._excluded = 0.0
        self.finish_status = "stopped"
        self._emit("start", message=f"{self.name} started")
        grid: Optional[Grid] = None
        try:
            grid = self._run()
        except SolverStopped as stop:
            self.finish_status = stop.reason
            grid = self.best_grid
        elapsed = self.elapsed()

        # Success is decided ONLY by the full validator, never by an algorithm's own opinion.
        solved = grid is not None and is_valid_solution(self.puzzle, grid)
        status = "solved" if solved else self.finish_status
        if status == "solved" and not solved:
            status = "stopped"
        violations = count_violations(self.puzzle, grid) if grid is not None else None
        result = SolverResult(
            algorithm=self.name, solved=solved, grid=copy_grid(grid) if grid is not None else None,
            violations=violations, execution_time=elapsed, status=status, nodes=self.nodes,
            backtracks=self.backtracks, constraint_checks=self.constraint_checks,
            generations=self.generations, fitness_evaluations=self.fitness_evaluations,
            local_search_ops=self.local_search_ops, best_fitness=self.best_fitness,
            history=list(self.history), extra=dict(self.extra),
            message=self._describe(solved, status, violations),
        )
        self._emit("finished", grid=copy_grid(grid) if grid is not None else None,
                   fitness=self.best_fitness, message=result.message,
                   generation=self.generations or 0)
        return result

    def _describe(self, solved: bool, status: str, violations: Optional[int]) -> str:
        if solved:
            return f"{self.name}: valid solution found and verified in {self.elapsed():.3f}s."
        reasons = {
            "no_solution": "search space exhausted - the puzzle has no solution",
            "max_generations": "maximum generations reached",
            "time_limit": "time limit reached",
            "stopped": "stopped by the user",
        }
        text = f"{self.name}: NO valid solution ({reasons.get(status, status)})."
        if violations is not None:
            text += f" Best candidate still has {violations} violation(s)."
        return text
