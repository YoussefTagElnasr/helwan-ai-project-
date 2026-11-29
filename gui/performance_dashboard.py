"""Performance dashboard: comparison table, charts and repeated-run success rates."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from algorithms import ALGORITHM_KEYS, SHORT_NAMES
from gui import theme
from models.solution import SolverResult
from utils.helpers import parse_int
from utils.metrics import comparison_table, format_time


class PerformanceDashboard(ttk.Frame):
    def __init__(self, master, on_run_all: Callable[[], None], on_run_repeated: Callable[[int], None],
                 on_stop: Callable[[], None]) -> None:
        super().__init__(master, padding=10)
        self.results: Dict[str, SolverResult] = {}
        self.repeat_summary: Dict[str, dict] = {}
        self._on_run_repeated = on_run_repeated

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.run_all_btn = ttk.Button(bar, text="Run all three on this puzzle", style="Accent.TButton", command=on_run_all)
        self.run_all_btn.pack(side="left")
        ttk.Label(bar, text="   Repeated runs (GA/MA):").pack(side="left")
        self.runs_var = tk.StringVar(value="10")
        ttk.Spinbox(bar, from_=2, to=100, width=4, textvariable=self.runs_var).pack(side="left", padx=4)
        self.repeat_btn = ttk.Button(bar, text="Run repeated experiment", command=self._repeat_clicked)
        self.repeat_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(bar, text="Stop", command=on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.progress_var = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.progress_var, style="Muted.TLabel").pack(side="left", padx=12)

        # --- comparison table
        columns = ("metric", "bt", "ga", "ma")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=11)
        self.tree.heading("metric", text="Metric")
        self.tree.column("metric", width=230, anchor="w")
        for key in ALGORITHM_KEYS:
            self.tree.heading(key, text=SHORT_NAMES[key])
            self.tree.column(key, width=170, anchor="center")
        self.tree.pack(fill="x", pady=(10, 6))
        self.note = ttk.Label(
            self, style="Muted.TLabel", wraplength=1100, justify="left",
            text="All values are measured. N/A = the metric does not apply to that algorithm. Execution time excludes "
                 "animation delays and pauses. GA/MA stop at a solution, the max-generation limit or the shared time limit; "
                 "Backtracking stops at the first solution, when the search space is exhausted, or at the shared time limit. "
                 "Local-search operations (MA) = neighbouring swaps evaluated; they are also counted in Fitness Evaluations.")
        self.note.pack(fill="x")

        # --- charts
        self.figure = Figure(figsize=(11.5, 3.5), dpi=100, facecolor=theme.BG)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=(6, 0))
        self.refresh()

    # ------------------------------------------------------------------ public API
    def set_results(self, results: Dict[str, SolverResult]) -> None:
        self.results = dict(results)
        self.refresh()

    def set_repeat_summary(self, summary: Dict[str, dict]) -> None:
        self.repeat_summary = dict(summary)
        self.refresh()

    def clear(self) -> None:
        self.results, self.repeat_summary = {}, {}
        self.refresh()

    def set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        self.run_all_btn.configure(state=state)
        self.repeat_btn.configure(state=state)
        self.stop_btn.configure(state="normal" if busy else "disabled")

    def set_progress(self, text: str) -> None:
        self.progress_var.set(text)

    # ------------------------------------------------------------------ internals
    def _repeat_clicked(self) -> None:
        try:
            runs = parse_int(self.runs_var.get(), "Number of runs", 2, 100)
        except ValueError as exc:
            from tkinter import messagebox
            messagebox.showerror("Invalid input", str(exc))
            return
        self._on_run_repeated(runs)

    def refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for row in comparison_table(self.results):
            self.tree.insert("", "end", values=row)
        self._draw_charts()

    def _style_axes(self, ax, title: str) -> None:
        ax.set_facecolor(theme.CARD)
        ax.set_title(title, fontsize=10, fontweight="bold", color=theme.TEXT, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(theme.BORDER)
        ax.tick_params(colors=theme.MUTED, labelsize=8)
        ax.grid(axis="y", color=theme.BORDER, linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)

    def _empty(self, ax, message: str) -> None:
        ax.text(0.5, 0.5, message, ha="center", va="center", color=theme.MUTED, fontsize=9, transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])

    def _draw_charts(self) -> None:
        self.figure.clear()
        ax_time, ax_fit, ax_succ = self.figure.subplots(1, 3)

        # 1) execution time
        self._style_axes(ax_time, "Execution time")
        ax_time.set_ylabel("seconds (log scale if spread is large)", fontsize=8, color=theme.MUTED)
        keys = [k for k in ALGORITHM_KEYS if k in self.results]
        if keys:
            times = [max(self.results[k].execution_time, 1e-6) for k in keys]
            bars = ax_time.bar([SHORT_NAMES[k] for k in keys], times, color=[theme.SERIES[k] for k in keys], width=0.55)
            if max(times) / min(times) > 50:
                ax_time.set_yscale("log")
            for bar, k, t in zip(bars, keys, times):
                label = format_time(self.results[k].execution_time) + ("" if self.results[k].solved else "\n(unsolved)")
                ax_time.annotate(label, (bar.get_x() + bar.get_width() / 2, t), ha="center", va="bottom",
                                 fontsize=8, color=theme.TEXT, xytext=(0, 2), textcoords="offset points")
            ax_time.margins(y=0.25)
        else:
            self._empty(ax_time, "Run an algorithm to see timings")

        # 2) fitness progression
        self._style_axes(ax_fit, "Best fitness per generation")
        plotted = False
        for k in ("ga", "ma"):
            res = self.results.get(k)
            if res and res.history:
                ax_fit.plot(range(len(res.history)), res.history, color=theme.SERIES[k], linewidth=1.8,
                            label=f"{SHORT_NAMES[k]} ({'solved' if res.solved else 'unsolved'})")
                plotted = True
        if plotted:
            ax_fit.set_xlabel("generation", fontsize=8, color=theme.MUTED)
            ax_fit.set_ylabel("penalty (lower = better)", fontsize=8, color=theme.MUTED)
            ax_fit.legend(fontsize=8, frameon=False)
            ax_fit.set_ylim(bottom=0)
        else:
            self._empty(ax_fit, "Run GA or MA to see fitness progression")

        # 3) success rates over repeated runs
        self._style_axes(ax_succ, "Success rate, repeated runs")
        if self.repeat_summary:
            ks = [k for k in ALGORITHM_KEYS if k in self.repeat_summary]
            rates = [100 * self.repeat_summary[k]["success_rate"] for k in ks]
            bars = ax_succ.bar([SHORT_NAMES[k] for k in ks], rates, color=[theme.SERIES[k] for k in ks], width=0.55)
            ax_succ.set_ylim(0, 118)
            ax_succ.set_ylabel("% of runs solved", fontsize=8, color=theme.MUTED)
            for bar, k in zip(bars, ks):
                s = self.repeat_summary[k]
                ax_succ.annotate(f"{s['solved']}/{s['runs']}\nmean {format_time(s['mean_time'])}",
                                 (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom",
                                 fontsize=8, xytext=(0, 2), textcoords="offset points", color=theme.TEXT)
        else:
            self._empty(ax_succ, "Optional: run a repeated experiment")
        self.figure.tight_layout(pad=1.2)
        self.canvas.draw_idle()
