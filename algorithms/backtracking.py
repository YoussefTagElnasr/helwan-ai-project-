"""Backtracking Search for KenKen (depth-first, with MRV, forward checking and cage propagation).

How it works
------------
* The search starts from an EMPTY grid and assigns one cell at a time (depth-first).
* Variable ordering: **MRV** - always branch on the unassigned cell with the fewest remaining
  candidate digits (ties broken by the *degree* heuristic: most unassigned row/column peers).
* Before an assignment is accepted it is checked against the row, column and cage constraints
  (``ConstraintModel.assignment_consistent``).
* **Forward checking / constraint propagation** (``_propagate``): after each assignment
    - the digit is removed from the domains of all row and column peers (all-different),
    - every touched cage is made *arc-consistent*: only digits that still appear in some
      satisfying cage tuple remain in the cells' domains,
    - a cell whose domain becomes a single digit propagates in turn,
  and an empty domain (a *wipe-out*) makes the branch fail immediately, before it is explored.
* If an assignment fails, it is undone (a **backtrack**) and the next digit is tried.
* The search stops at the first complete assignment; the full validator then confirms it.

Metrics
-------
nodes             = number of (cell, digit) assignments attempted
backtracks        = number of attempted assignments that were undone
constraint_checks = number of individual row / column / cage constraint evaluations

Complexity: worst case O(N^(N*N)) time (exponential), but MRV + propagation prune almost all
of it in practice. Space is O(N^2) per recursion level, with a depth of at most N^2.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Set

from algorithms.base_solver import BaseSolver, EventCallback
from core.constraints import ConstraintModel
from models.puzzle import Puzzle
from utils.helpers import Grid, copy_grid, empty_grid


class BacktrackingSolver(BaseSolver):
    name = "Backtracking"

    def __init__(self, puzzle: Puzzle, time_limit: Optional[float] = None,
                 callback: Optional[EventCallback] = None, step_delay: float = 0.0) -> None:
        super().__init__(puzzle, time_limit, callback, step_delay)
        self.model = ConstraintModel(puzzle)     # raises ValueError for structurally invalid puzzles
        self.n = puzzle.size
        self._grid: Grid = empty_grid(self.n)
        self._solutions: List[Grid] = []
        self._limit = 1

    # ------------------------------------------------------------------ public API
    def _run(self) -> Optional[Grid]:
        self._search_all(limit=1)
        if self._solutions:
            self.finish_status = "solved"
            return self._solutions[0]
        self.finish_status = "no_solution"
        return None

    def find_solutions(self, limit: int = 2) -> List[Grid]:
        """Return up to ``limit`` distinct solutions (used to validate puzzles / check uniqueness)."""
        self._search_all(limit=limit)
        return [copy_grid(s) for s in self._solutions]

    # ------------------------------------------------------------------ search
    def _search_all(self, limit: int) -> None:
        self.nodes = self.backtracks = self.constraint_checks = 0
        self._grid = empty_grid(self.n)
        self.best_grid = self._grid
        self._solutions = []
        self._limit = limit
        domains = self.model.initial_domains()
        # Root propagation: node/arc consistency before any guessing.
        if all(domains) and self._propagate(domains, deque(range(self.n * self.n))):
            self._search(domains)

    def _select_cell(self, domains: List[int]) -> Optional[int]:
        """MRV with degree tie-break. Returns None when every cell is assigned."""
        n = self.n
        best, best_size, best_degree = None, 99, -1
        for idx in range(n * n):
            r, c = divmod(idx, n)
            if self._grid[r][c]:
                continue
            size = domains[idx].bit_count()
            if size > best_size:
                continue
            degree = sum(1 for p in self.model.peers[idx] if not self._grid[p // n][p % n])
            if size < best_size or degree > best_degree:
                best, best_size, best_degree = idx, size, degree
        return best

    def _search(self, domains: List[int]) -> bool:
        """Depth-first step. Returns True when the requested number of solutions was reached."""
        self._checkpoint()
        idx = self._select_cell(domains)
        n = self.n
        if idx is None:                                   # all cells assigned -> solution
            self._solutions.append(copy_grid(self._grid))
            self.best_grid = self._solutions[0]
            return len(self._solutions) >= self._limit
        row, col = divmod(idx, n)
        mask = domains[idx]
        for value in range(1, n + 1):
            if not (mask >> value) & 1:
                continue
            self.nodes += 1
            # 1) explicit constraint check (row + column + cage) before accepting the value
            self.constraint_checks += 3
            if not self.model.assignment_consistent(self._grid, row, col, value):
                self._note_backtrack(row, col, value)
                continue
            self._grid[row][col] = value
            # 2) forward checking + propagation on a copy of the domains
            child = domains[:]
            child[idx] = 1 << value
            if self._propagate(child, deque([idx])):
                if self.wants_events:
                    self._emit("assign", grid=copy_grid(self._grid), cell=(row, col), value=value,
                               message=f"Assign {value} to cell ({row + 1},{col + 1})")
                if self._search(child):
                    return True
                self._grid[row][col] = 0                  # subtree exhausted -> undo
            else:
                self._grid[row][col] = 0                  # wipe-out -> undo immediately
            self._note_backtrack(row, col, value)
        return False

    def _note_backtrack(self, row: int, col: int, value: int) -> None:
        self.backtracks += 1
        if self.wants_events:
            self._emit("backtrack", grid=copy_grid(self._grid), cell=(row, col), value=value,
                       message=f"Backtrack: {value} at cell ({row + 1},{col + 1}) fails")

    # ------------------------------------------------------------------ propagation
    def _propagate(self, domains: List[int], queue: Deque[int]) -> bool:
        """Forward checking + cage arc consistency. Mutates ``domains``; False on a wipe-out."""
        model = self.model
        queued: Set[int] = set(queue)
        while queue:
            idx = queue.popleft()
            queued.discard(idx)
            dom = domains[idx]
            if dom == 0:
                return False
            if dom & (dom - 1) == 0:                      # single value left -> remove from peers
                for peer in model.peers[idx]:
                    self.constraint_checks += 1
                    if domains[peer] & dom:
                        new = domains[peer] & ~dom
                        if new == 0:
                            return False
                        domains[peer] = new
                        if peer not in queued:
                            queued.add(peer)
                            queue.append(peer)
            # cage arc consistency: keep only digits supported by a satisfying tuple
            self.constraint_checks += 1
            ci = model.cage_of[idx]
            cells = model.cage_cells[ci]
            allowed = [0] * len(cells)
            supported = False
            for tup in model.cage_tuples[ci]:
                for pos, v in enumerate(tup):
                    if not (domains[cells[pos]] >> v) & 1:
                        break
                else:
                    supported = True
                    for pos, v in enumerate(tup):
                        allowed[pos] |= 1 << v
            if not supported:
                return False
            for pos, cell in enumerate(cells):
                new = domains[cell] & allowed[pos]
                if new != domains[cell]:
                    if new == 0:
                        return False
                    domains[cell] = new
                    if cell not in queued:
                        queued.add(cell)
                        queue.append(cell)
        return True
