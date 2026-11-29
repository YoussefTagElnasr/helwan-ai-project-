"""Main window: dashboard, solver controls, live visualisation and tab integration.

Threading model
---------------
Solvers run in a worker thread. Their ``callback`` only puts tuples on a ``queue.Queue``; the
Tk main thread drains that queue every 30 ms (``_poll``) and is the ONLY code that touches
widgets. Each run has a token, so events from a stopped/reset run are silently discarded.
"""
from __future__ import annotations

import dataclasses
import gc
import queue
import random
import threading
import tkinter as tk
import traceback
from tkinter import messagebox, ttk
from typing import Any, Dict, Optional

from algorithms import ALGORITHM_KEYS, ALGORITHM_NAMES, make_solver
from algorithms.genetic_algorithm import GAParams
from algorithms.memetic_algorithm import MAParams
from core.puzzle_generator import generate_puzzle
from core.puzzle_loader import load_samples
from core.validator import find_conflicts, validate_puzzle
from gui import theme
from gui.performance_dashboard import PerformanceDashboard
from gui.puzzle_editor import PuzzleEditor
from gui.visualization import GridView
from models.puzzle import Puzzle
from models.solution import SolverEvent, SolverResult
from utils.helpers import parse_float, parse_int
from utils.metrics import format_time, run_repeated

DESCRIPTIONS = {
    "bt": "Depth-first search with MRV, forward checking and cage propagation. Exact: finds a solution or proves none exists.",
    "ga": "Evolves row-permutation grids with tournament selection, row crossover, swap mutation and elitism. Stochastic.",
    "ma": "The GA plus hill-climbing local search on offspring (row swaps that fix column/cage conflicts). Stochastic.",
}
# (attribute name, label, kind) for each algorithm's parameter panel
GA_FIELDS = [("population_size", "Population size", "int"), ("max_generations", "Max generations", "int"),
             ("crossover_rate", "Crossover rate (0-1)", "float"), ("mutation_rate", "Mutation rate per row (0-1)", "float"),
             ("elitism_count", "Elitism count", "int"), ("tournament_size", "Tournament size", "int"),
             ("stagnation_limit", "Stagnation limit (0=off)", "int"), ("seed", "Random seed (blank = random)", "seed")]
MA_FIELDS = GA_FIELDS + [("local_search_iterations", "Local-search iterations", "int"),
                         ("local_search_rate", "Local-search rate (0-1)", "float")]
SPEEDS = {"Slow": (0.35, 0.6), "Medium": (0.08, 0.15), "Fast": (0.015, 0.03), "Instant": (0.0, 0.0)}  # (BT, GA/MA)
STATE_COLORS = {"ok": "#1B7F3B", "bad": "#B42318", "info": theme.ACCENT}


class MainWindow(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("KenKen Solver - Backtracking, Genetic and Memetic Algorithms")
        self.geometry("1320x900")
        self.minsize(1180, 780)
        theme.apply_style(self)

        self.samples = load_samples()
        self.puzzle: Puzzle = self.samples[1]
        self.cage_of: Dict = {}
        self.results: Dict[str, SolverResult] = {}
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.token = 0
        self.worker: Optional[threading.Thread] = None
        self.current_solver = None
        self.stop_requested = threading.Event()
        self.mode: Optional[str] = None            # "single" | "all" | "repeat"

        self._build_header()
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.notebook = notebook
        self.solve_tab = ttk.Frame(notebook, padding=10)
        notebook.add(self.solve_tab, text="  Solve  ")
        self.editor = PuzzleEditor(notebook, self.samples, on_use=self._puzzle_from_editor)
        notebook.add(self.editor, text="  Puzzle Editor  ")
        self.dashboard = PerformanceDashboard(notebook, self.run_all, self.run_repeated, self.stop)
        notebook.add(self.dashboard, text="  Performance  ")
        self._build_solve_tab()
        self.set_puzzle(self.puzzle, validate=False)
        self._set_running(False)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._poll)

    # ================================================================== layout
    def _build_header(self) -> None:
        header = ttk.Frame(self, padding=(18, 12, 18, 6))
        header.pack(fill="x")
        ttk.Label(header, text="KenKen Puzzle Solver", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, style="Muted.TLabel",
                  text="Solve N×N KenKen puzzles with Backtracking Search, a Genetic Algorithm and a Memetic Algorithm "
                       "(GA + local search), watch the search, and compare real measurements.").pack(anchor="w")

    def _build_solve_tab(self) -> None:
        tab = self.solve_tab
        left = ttk.Frame(tab)
        left.pack(side="left", anchor="n")
        self.grid_view = GridView(left, canvas_size=520)
        self.grid_view.pack()
        self.legend = ttk.Label(left, style="Muted.TLabel", wraplength=520, justify="left",
                                text="Legend - green: value just assigned / solved cell · red: backtracked value or column "
                                     "conflict · orange: violated cage · yellow: cage being evaluated.")
        self.legend.pack(anchor="w", pady=(6, 0))
        self.puzzle_label = ttk.Label(left, style="Heading.TLabel")
        self.puzzle_label.pack(anchor="w", pady=(6, 0))

        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True, padx=(16, 0))

        # --- puzzle selection
        box = ttk.LabelFrame(right, text="Puzzle", padding=8)
        box.pack(fill="x")
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill="x")
        self.sample_var = tk.StringVar(value=self.puzzle.name)
        self.sample_box = ttk.Combobox(row, textvariable=self.sample_var, values=[p.name for p in self.samples],
                                       state="readonly", width=18)
        self.sample_box.pack(side="left")
        self.load_btn = ttk.Button(row, text="Load sample", command=self._load_sample)
        self.load_btn.pack(side="left", padx=4)
        ttk.Label(row, text="Size:", style="Card.TLabel").pack(side="left", padx=(12, 0))
        self.size_var = tk.StringVar(value="4")
        self.size_box = ttk.Combobox(row, textvariable=self.size_var, values=["3", "4", "5", "6"], width=3, state="readonly")
        self.size_box.pack(side="left", padx=4)
        self.gen_btn = ttk.Button(row, text="Generate random", command=self._generate)
        self.gen_btn.pack(side="left", padx=4)
        self.edit_btn = ttk.Button(row, text="Edit…", command=self._edit_current)
        self.edit_btn.pack(side="left", padx=4)

        # --- algorithm
        box = ttk.LabelFrame(right, text="Algorithm", padding=8)
        box.pack(fill="x", pady=(8, 0))
        self.alg_var = tk.StringVar(value="bt")
        for key in ALGORITHM_KEYS:
            ttk.Radiobutton(box, text=ALGORITHM_NAMES[key], value=key, variable=self.alg_var,
                            command=self._algorithm_changed).pack(anchor="w")
        self.alg_desc = ttk.Label(box, style="Muted.TLabel", background=theme.CARD, wraplength=640, justify="left")
        self.alg_desc.pack(anchor="w", pady=(4, 0))

        # --- parameters
        self.param_box = ttk.LabelFrame(right, text="Parameters", padding=8)
        self.param_box.pack(fill="x", pady=(8, 0))
        self.param_vars: Dict[str, Dict[str, tk.StringVar]] = {}
        for key, params, fields in (("ga", GAParams(), GA_FIELDS), ("ma", MAParams(), MA_FIELDS)):
            self.param_vars[key] = {name: tk.StringVar(value="" if getattr(params, name) is None else str(getattr(params, name)))
                                    for name, _, _ in fields}
        self.param_inner = ttk.Frame(self.param_box, style="Card.TFrame")
        self.param_inner.pack(fill="x")
        common = ttk.Frame(self.param_box, style="Card.TFrame")
        common.pack(fill="x", pady=(6, 0))
        ttk.Label(common, text="Time limit (s):", style="Card.TLabel").pack(side="left")
        self.time_limit_var = tk.StringVar(value="30")
        ttk.Entry(common, textvariable=self.time_limit_var, width=6).pack(side="left", padx=4)
        ttk.Label(common, text="Animation speed:", style="Card.TLabel").pack(side="left", padx=(12, 0))
        self.speed_var = tk.StringVar(value="Medium")
        ttk.Combobox(common, textvariable=self.speed_var, values=list(SPEEDS), width=8, state="readonly").pack(side="left", padx=4)

        # --- controls
        controls = ttk.Frame(right)
        controls.pack(fill="x", pady=(10, 0))
        self.start_btn = ttk.Button(controls, text="▶  Start", style="Accent.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.pause_btn = ttk.Button(controls, text="⏸  Pause", command=self.toggle_pause)
        self.pause_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(controls, text="■  Stop", command=self.stop)
        self.stop_btn.pack(side="left", padx=4)
        self.reset_btn = ttk.Button(controls, text="↺  Reset", command=self.reset)
        self.reset_btn.pack(side="left", padx=4)
        self.all_btn = ttk.Button(controls, text="Run all three & compare", command=self.run_all)
        self.all_btn.pack(side="left", padx=(16, 0))

        # --- status
        status = ttk.LabelFrame(right, text="Status", padding=8)
        status.pack(fill="x", pady=(10, 0))
        self.status_var = tk.StringVar(value="Ready. Choose an algorithm and press Start.")
        self.status_label = ttk.Label(status, textvariable=self.status_var, style="Status.TLabel", wraplength=640, justify="left")
        self.status_label.pack(anchor="w")
        grid = ttk.Frame(status, style="Card.TFrame")
        grid.pack(fill="x", pady=(6, 0))
        self.stat_vars: Dict[str, tk.StringVar] = {}
        names = [("elapsed", "Time"), ("generations", "Generation"), ("best_fitness", "Best fitness"),
                 ("nodes", "Nodes"), ("backtracks", "Backtracks"), ("constraint_checks", "Constraint checks"),
                 ("fitness_evaluations", "Fitness evals"), ("local_search_ops", "Local-search ops")]
        for i, (key, label) in enumerate(names):
            self.stat_vars[key] = tk.StringVar(value="-")
            ttk.Label(grid, text=label + ":", style="Card.TLabel", foreground=theme.MUTED).grid(row=i // 4 * 2, column=i % 4, sticky="w", padx=(0, 18))
            ttk.Label(grid, textvariable=self.stat_vars[key], style="Card.TLabel", font=(theme.FONT, 11, "bold")).grid(row=i // 4 * 2 + 1, column=i % 4, sticky="w", padx=(0, 18))

        # --- log
        logbox = ttk.LabelFrame(right, text="Log", padding=6)
        logbox.pack(fill="both", expand=True, pady=(10, 0))
        self.log = tk.Text(logbox, height=6, wrap="word", state="disabled", bg=theme.CARD, relief="flat",
                           font=(theme.FONT, 9))
        self.log.pack(fill="both", expand=True)
        self._algorithm_changed()

    # ================================================================== puzzle handling
    def set_puzzle(self, puzzle: Puzzle, validate: bool = True) -> bool:
        """Make ``puzzle`` the active puzzle (validating it first). Returns False if rejected."""
        if validate:
            report = validate_puzzle(puzzle)
            if not report.ok:
                messagebox.showerror("Invalid puzzle", report.summary())
                return False
            if report.warnings:
                self._log(report.summary())
        self.token += 1                                  # discard events of any previous run
        self.puzzle = puzzle
        self.cage_of = puzzle.cell_to_cage()
        self.results = {}
        self.dashboard.clear()
        self.grid_view.set_puzzle(puzzle)
        self.grid_view.set_state(None, {})
        self.puzzle_label.configure(text=f"{puzzle.name or 'Puzzle'} - {puzzle.size}×{puzzle.size}, {len(puzzle.cages)} cages")
        self._reset_stats()
        self._status("Puzzle loaded. Choose an algorithm and press Start.", "info")
        return True

    def _load_sample(self) -> None:
        for puzzle in self.samples:
            if puzzle.name == self.sample_var.get():
                self.size_var.set(str(puzzle.size))
                self.set_puzzle(puzzle, validate=False)     # bundled samples are verified by the test-suite
                return

    def _generate(self) -> None:
        size = int(self.size_var.get())
        puzzle = generate_puzzle(size, random.Random())
        puzzle.name = f"Generated {size}x{size}" + (" (multiple solutions)" if "multiple" in puzzle.name else "")
        self.set_puzzle(puzzle)

    def _edit_current(self) -> None:
        self.editor.set_puzzle(self.puzzle)
        self.notebook.select(self.editor)

    def _puzzle_from_editor(self, puzzle: Puzzle) -> None:
        if self.set_puzzle(puzzle, validate=False):         # the editor already validated it
            self.notebook.select(self.solve_tab)

    # ================================================================== parameters
    def _algorithm_changed(self) -> None:
        key = self.alg_var.get()
        self.alg_desc.configure(text=DESCRIPTIONS[key])
        for child in self.param_inner.winfo_children():
            child.destroy()
        if key == "bt":
            ttk.Label(self.param_inner, style="Card.TLabel", foreground=theme.MUTED,
                      text="Backtracking has no tunable parameters (deterministic).").pack(anchor="w")
            return
        fields = GA_FIELDS if key == "ga" else MA_FIELDS
        for i, (name, label, _) in enumerate(fields):
            col = (i % 2) * 2
            ttk.Label(self.param_inner, text=label, style="Card.TLabel").grid(row=i // 2, column=col, sticky="w", padx=(0, 6), pady=2)
            ttk.Entry(self.param_inner, textvariable=self.param_vars[key][name], width=9).grid(
                row=i // 2, column=col + 1, sticky="w", padx=(0, 18), pady=2)

    def _read_params(self, key: str):
        """Parse and validate the parameter fields. Raises ValueError with a readable message."""
        if key == "bt":
            return None
        fields = GA_FIELDS if key == "ga" else MA_FIELDS
        values: Dict[str, Any] = {}
        for name, label, kind in fields:
            text = self.param_vars[key][name].get()
            if kind == "int":
                values[name] = parse_int(text, label)
            elif kind == "float":
                values[name] = parse_float(text, label)
            else:
                values[name] = parse_int(text, label) if text.strip() else None
        params = (GAParams if key == "ga" else MAParams)(**values)
        params.validate()
        return params

    def _read_time_limit(self) -> float:
        return parse_float(self.time_limit_var.get(), "Time limit", 0.1)

    # ================================================================== run control
    def _set_running(self, running: bool, mode: Optional[str] = None) -> None:
        self.mode = mode if running else None
        idle = "disabled" if running else "normal"
        for widget in (self.start_btn, self.all_btn, self.load_btn, self.gen_btn, self.edit_btn, self.reset_btn):
            widget.configure(state=idle)
        self.stop_btn.configure(state="normal" if running else "disabled")
        self.pause_btn.configure(state="normal" if running and mode == "single" else "disabled")
        self.pause_btn.configure(text="⏸  Pause")
        self.dashboard.set_busy(running)
        if not running:
            self.reset_btn.configure(state="normal")

    def _launch(self, mode: str, target) -> None:
        self.token += 1
        token = self.token
        self.stop_requested.clear()
        self._set_running(True, mode)

        def runner() -> None:
            try:
                target(token)
            except Exception:                                    # report instead of dying silently
                self.events.put(("error", token, traceback.format_exc()))
        self.worker = threading.Thread(target=runner, daemon=True)
        self.worker.start()

    def start(self) -> None:
        """Run the selected algorithm with live visualisation."""
        key = self.alg_var.get()
        try:
            params, limit = self._read_params(key), self._read_time_limit()
        except ValueError as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return
        delay = SPEEDS[self.speed_var.get()][0 if key == "bt" else 1]
        self.grid_view.set_state(None, {})
        self._reset_stats()
        self._log(f"--- {ALGORITHM_NAMES[key]} on {self.puzzle.name or 'puzzle'} ---")
        self._status(f"Running {ALGORITHM_NAMES[key]}…", "info")

        def work(token: int) -> None:
            solver = make_solver(key, self.puzzle, params, limit, lambda ev: self.events.put(("event", token, ev)), delay)
            self._register_solver(solver)
            result = solver.solve()
            self.events.put(("done", token, key, result))
            self.events.put(("finished", token))
        self._launch("single", work)

    def run_all(self) -> None:
        """Run BT, GA and MA one after another on the same puzzle (no animation, for fair timing)."""
        try:
            params = {k: self._read_params(k) for k in ("ga", "ma")}
            limit = self._read_time_limit()
        except ValueError as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return
        self.results = {}
        self.dashboard.clear()
        self._reset_stats()
        self._log(f"--- Comparison run on {self.puzzle.name or 'puzzle'} (shared time limit {limit:g}s) ---")

        def work(token: int) -> None:
            for key in ALGORITHM_KEYS:
                if self.stop_requested.is_set():
                    break
                self.events.put(("progress", token, f"Running {ALGORITHM_NAMES[key]}…"))
                solver = make_solver(key, self.puzzle, params.get(key), limit)
                self._register_solver(solver)
                self.events.put(("done", token, key, solver.solve()))
            self.events.put(("finished", token))
        self._launch("all", work)

    def run_repeated(self, runs: int) -> None:
        try:
            params = {k: self._read_params(k) for k in ("ga", "ma")}
            limit = self._read_time_limit()
        except ValueError as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return
        self._log(f"--- Repeated experiment: {runs} runs of GA and MA (seeds 0..{runs - 1}) ---")

        def work(token: int) -> None:
            summary = run_repeated(self.puzzle, runs, params, limit,
                                   progress=lambda text: self.events.put(("progress", token, text)),
                                   stop_event=self.stop_requested,
                                   current_solver_setter=self._register_solver)
            self.events.put(("repeat_done", token, summary))
            self.events.put(("finished", token))
        self._launch("repeat", work)

    def _register_solver(self, solver) -> None:
        """Called from the worker thread: remember the solver, and honour a Stop pressed before it existed."""
        self.current_solver = solver
        if self.stop_requested.is_set():
            solver.stop()

    def toggle_pause(self) -> None:
        solver = self.current_solver
        if solver is None or self.mode != "single":
            return
        if solver.paused:
            solver.resume()
            self.pause_btn.configure(text="⏸  Pause")
            self._status("Running…", "info")
        else:
            solver.pause()
            self.pause_btn.configure(text="▶  Resume")
            self._status("Paused.", "info")

    def stop(self) -> None:
        self.stop_requested.set()
        if self.current_solver is not None:
            self.current_solver.stop()
        self._status("Stopping…", "info")

    def reset(self) -> None:
        """Stop any run, clear the board and the status panel (comparison results are kept)."""
        self.stop()
        self.token += 1
        self.grid_view.set_state(None, {})
        self._reset_stats()
        self._status("Board reset. Choose an algorithm and press Start.", "info")
        self._set_running(False)

    # ================================================================== event pump (main thread only)
    def _poll(self) -> None:
        last_progress: Optional[SolverEvent] = None
        try:
            for _ in range(1000):
                item = self.events.get_nowait()
                kind, token = item[0], item[1]
                if token != self.token:
                    continue
                if kind == "event":
                    ev: SolverEvent = item[2]
                    if ev.kind in ("assign", "backtrack", "generation"):
                        last_progress = ev                  # coalesce: draw only the newest frame
                    elif ev.kind == "start":
                        self._status(ev.message, "info")
                elif kind == "progress":
                    self.dashboard.set_progress(item[2])
                    self._status(item[2], "info")
                elif kind == "done":
                    last_progress = None                    # the final result supersedes older frames
                    self._on_result(item[2], item[3])
                elif kind == "repeat_done":
                    self.dashboard.set_repeat_summary(item[2])
                    for key, s in item[2].items():
                        self._log(f"{key.upper()}: solved {s['solved']}/{s['runs']} "
                                  f"(mean time {format_time(s['mean_time'])})")
                elif kind == "finished":
                    self._on_finished()
                elif kind == "error":
                    self._set_running(False)
                    self._status("An internal error occurred.", "bad")
                    messagebox.showerror("Error", item[2])
        except queue.Empty:
            pass
        if last_progress is not None:
            self._show_progress(last_progress)
        self.after(30, self._poll)

    def _show_progress(self, ev: SolverEvent) -> None:
        fills: Dict = {}
        if ev.kind in ("assign", "backtrack") and ev.cell is not None:
            ci = self.cage_of.get(ev.cell)
            if ci is not None:
                for cell in self.puzzle.cages[ci].cells:     # the cage whose constraint is being evaluated
                    fills[cell] = theme.FOCUS_FILL
            fills[ev.cell] = theme.OK_FILL if ev.kind == "assign" else theme.BAD_FILL
            self._status(ev.message, "info")
        elif ev.kind == "generation" and ev.grid is not None:
            fills = self._conflict_fills(ev.grid)
            self._status(f"Generation {ev.generation}: best fitness {ev.fitness:.3f}", "info")
        self.grid_view.set_state(ev.grid, fills)
        self._update_stats(ev.stats, ev.generation if ev.kind == "generation" else None)

    def _conflict_fills(self, grid) -> Dict:
        cells, bad = find_conflicts(self.puzzle, grid)
        fills = {}
        for ci in bad:
            for cell in self.puzzle.cages[ci].cells:
                fills[cell] = theme.WARN_FILL
        for cell in cells:
            fills[cell] = theme.BAD_FILL
        return fills

    def _on_result(self, key: str, result: SolverResult) -> None:
        self.results[key] = result
        self.dashboard.set_results(self.results)
        self._log(result.message)
        self._update_stats({"elapsed": result.execution_time, "nodes": result.nodes, "backtracks": result.backtracks,
                            "constraint_checks": result.constraint_checks, "generations": result.generations,
                            "fitness_evaluations": result.fitness_evaluations,
                            "local_search_ops": result.local_search_ops, "best_fitness": result.best_fitness})
        if result.grid is not None:
            if result.solved:
                fills = {(r, c): theme.OK_FILL for r in range(self.puzzle.size) for c in range(self.puzzle.size)}
            else:
                fills = self._conflict_fills(result.grid)
            self.grid_view.set_state(result.grid, fills)
        else:
            self.grid_view.set_state(None, {})
        self._status(result.message, "ok" if result.solved else "bad")

    def _on_finished(self) -> None:
        mode = self.mode
        self._set_running(False)
        self.dashboard.set_progress("")
        if mode in ("all", "repeat"):
            self.notebook.select(self.dashboard)

    # ================================================================== small helpers
    def _status(self, text: str, tone: str) -> None:
        self.status_var.set(text)
        self.status_label.configure(foreground=STATE_COLORS.get(tone, theme.TEXT))

    def _reset_stats(self) -> None:
        for var in self.stat_vars.values():
            var.set("-")

    def _update_stats(self, stats: Dict[str, Any], generation: Optional[int] = None) -> None:
        for key, var in self.stat_vars.items():
            value = stats.get(key)
            if value is None:
                continue
            if key == "elapsed":
                var.set(format_time(value))
            elif key == "best_fitness":
                var.set(f"{value:.3f}")
            else:
                var.set(f"{value:,}")

    def _log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _on_close(self) -> None:
        self.stop_requested.set()
        if self.current_solver is not None:
            self.current_solver.stop()
        self.destroy()
        gc.collect()           # finalise Tk objects here (main thread), not inside a solver thread
