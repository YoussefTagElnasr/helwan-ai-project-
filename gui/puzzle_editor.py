"""Puzzle editor: build a KenKen puzzle cage by cage.

Workflow: pick a grid size -> click/drag cells to select them -> choose an operation and
target -> "Add cage". Selected cells must be unused, connected, and fit the operation.
Validation messages come from ``core.validator`` so the editor and the solvers agree.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, List, Optional, Set, Tuple

from core.puzzle_loader import PuzzleFormatError, load_puzzle, save_puzzle
from core.validator import validate_puzzle
from gui import theme
from gui.visualization import GridView
from models.cage import Cage
from models.puzzle import Puzzle
from utils.helpers import parse_int

Cell = Tuple[int, int]
OP_CHOICES = {"+  (add)": "+", "-  (subtract)": "-", "×  (multiply)": "×", "÷  (divide)": "÷"}


class PuzzleEditor(ttk.Frame):
    def __init__(self, master, samples: List[Puzzle], on_use: Callable[[Puzzle], None]) -> None:
        super().__init__(master, padding=10)
        self.samples = samples
        self.on_use = on_use
        self.size = 4
        self.cages: List[Cage] = []
        self.selection: Set[Cell] = set()
        self._drag_adds = True

        # ---------------- left: grid
        left = ttk.Frame(self)
        left.pack(side="left", anchor="n")
        self.view = GridView(left, canvas_size=520)
        self.view.tint_cages = True
        self.view.show_uncaged = True
        self.view.pack()
        self.view.bind("<Button-1>", self._on_click)
        self.view.bind("<B1-Motion>", self._on_drag)
        ttk.Label(left, style="Muted.TLabel", wraplength=520, justify="left",
                  text="Click or drag over cells to select them. Grey cells are not in any cage yet. "
                       "Click a cell that already has a cage to select that cage in the list.").pack(anchor="w", pady=(6, 0))

        # ---------------- right: controls
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        setup = ttk.LabelFrame(right, text="1. Grid and samples", padding=8)
        setup.pack(fill="x")
        row = ttk.Frame(setup, style="Card.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Size:", style="Card.TLabel").pack(side="left")
        self.size_var = tk.StringVar(value="4")
        size_box = ttk.Combobox(row, textvariable=self.size_var, values=["3", "4", "5", "6"], width=4, state="readonly")
        size_box.pack(side="left", padx=4)
        size_box.bind("<<ComboboxSelected>>", lambda _e: self._change_size())
        ttk.Button(row, text="New blank puzzle", command=self.reset).pack(side="left", padx=4)
        row2 = ttk.Frame(setup, style="Card.TFrame")
        row2.pack(fill="x", pady=(6, 0))
        self.sample_var = tk.StringVar()
        self.sample_box = ttk.Combobox(row2, textvariable=self.sample_var, values=[p.name for p in samples],
                                       state="readonly", width=22)
        self.sample_box.pack(side="left")
        ttk.Button(row2, text="Load sample", command=self._load_sample).pack(side="left", padx=4)

        cage_box = ttk.LabelFrame(right, text="2. Define a cage from the selected cells", padding=8)
        cage_box.pack(fill="x", pady=(8, 0))
        row = ttk.Frame(cage_box, style="Card.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Operation:", style="Card.TLabel").pack(side="left")
        self.op_var = tk.StringVar(value="+  (add)")
        ttk.Combobox(row, textvariable=self.op_var, values=list(OP_CHOICES), width=14, state="readonly").pack(side="left", padx=4)
        ttk.Label(row, text="Target:", style="Card.TLabel").pack(side="left", padx=(8, 0))
        self.target_var = tk.StringVar()
        entry = ttk.Entry(row, textvariable=self.target_var, width=6)
        entry.pack(side="left", padx=4)
        entry.bind("<Return>", lambda _e: self._add_cage())
        self.selection_label = ttk.Label(cage_box, text="0 cells selected", style="Muted.TLabel", background=theme.CARD)
        self.selection_label.pack(anchor="w", pady=(4, 0))
        ttk.Label(cage_box, style="Muted.TLabel", background=theme.CARD, wraplength=420, justify="left",
                  text="One selected cell = single-cell cage (the target is the digit; operation ignored). "
                       "- and ÷ need exactly 2 cells; + and × accept any size.").pack(anchor="w")
        row = ttk.Frame(cage_box, style="Card.TFrame")
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Add cage", style="Accent.TButton", command=self._add_cage).pack(side="left")
        ttk.Button(row, text="Clear selection", command=self._clear_selection).pack(side="left", padx=4)

        list_box = ttk.LabelFrame(right, text="3. Cages", padding=8)
        list_box.pack(fill="both", expand=True, pady=(8, 0))
        self.tree = ttk.Treeview(list_box, columns=("n", "target", "op", "cells"), show="headings", height=7)
        for col, text, width in (("n", "#", 36), ("target", "Target", 60), ("op", "Op", 44), ("cells", "Cells (row,col)", 320)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="w")
        self.tree.pack(fill="both", expand=True)
        row = ttk.Frame(list_box, style="Card.TFrame")
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Delete selected cage", command=self._delete_cage).pack(side="left")
        ttk.Button(row, text="Clear all cages", command=self._clear_cages).pack(side="left", padx=4)

        actions = ttk.Frame(right)
        actions.pack(fill="x", pady=(8, 0))
        ttk.Button(actions, text="Validate", command=self.validate).pack(side="left")
        ttk.Button(actions, text="Use in solver  ▶", style="Accent.TButton", command=self._use).pack(side="left", padx=4)
        ttk.Button(actions, text="Save…", command=self._save).pack(side="left", padx=(12, 0))
        ttk.Button(actions, text="Open…", command=self._open).pack(side="left", padx=4)

        self.message = tk.Text(right, height=5, wrap="word", bg=theme.CARD, fg=theme.TEXT, relief="flat",
                               highlightthickness=1, highlightbackground=theme.BORDER, font=(theme.FONT, 9))
        self.message.pack(fill="x", pady=(8, 0))
        self.message.configure(state="disabled")
        self.reset()

    # ------------------------------------------------------------------ public API
    def current_puzzle(self, name: str = "Custom puzzle") -> Puzzle:
        return Puzzle(self.size, list(self.cages), name)

    def set_puzzle(self, puzzle: Puzzle) -> None:
        self.size = puzzle.size
        self.size_var.set(str(puzzle.size))
        self.cages = list(puzzle.cages)
        self.selection.clear()
        self._refresh()
        self._say(f"Loaded '{puzzle.name or 'puzzle'}'.")

    def reset(self) -> None:
        """Blank puzzle of the selected size."""
        self.size = int(self.size_var.get())
        self.cages, self.selection = [], set()
        self._refresh()
        self._say("New blank puzzle. Select cells, then add a cage.")

    # ------------------------------------------------------------------ helpers
    def _say(self, text: str) -> None:
        self.message.configure(state="normal")
        self.message.delete("1.0", "end")
        self.message.insert("1.0", text)
        self.message.configure(state="disabled")

    def _refresh(self) -> None:
        self.view.set_puzzle(Puzzle(self.size, self.cages), redraw=False)
        self.view.set_state(values=None, fills={}, selection=self.selection)
        self.selection_label.configure(text=f"{len(self.selection)} cell(s) selected")
        self.tree.delete(*self.tree.get_children())
        for i, cage in enumerate(self.cages, start=1):
            self.tree.insert("", "end", iid=str(i - 1), values=(i, cage.target, cage.operation or "–",
                                                                 " ".join(f"({r + 1},{c + 1})" for r, c in cage.cells)))

    def _cage_index_at(self, cell: Cell) -> Optional[int]:
        for i, cage in enumerate(self.cages):
            if cell in cage.cells:
                return i
        return None

    # ------------------------------------------------------------------ mouse
    def _on_click(self, event) -> None:
        cell = self.view.cell_at(event.x, event.y)
        if cell is None:
            return
        idx = self._cage_index_at(cell)
        if idx is not None:                                   # existing cage: select it in the list
            self.tree.selection_set(str(idx))
            self.tree.see(str(idx))
            self._say(f"Cage {idx + 1} selected ({self.cages[idx].label}). Press 'Delete selected cage' to remove it.")
            return
        self._drag_adds = cell not in self.selection
        self._toggle(cell, add=self._drag_adds)

    def _on_drag(self, event) -> None:
        cell = self.view.cell_at(event.x, event.y)
        if cell is not None and self._cage_index_at(cell) is None:
            self._toggle(cell, add=self._drag_adds)

    def _toggle(self, cell: Cell, add: bool) -> None:
        if add:
            self.selection.add(cell)
        else:
            self.selection.discard(cell)
        self._refresh()

    # ------------------------------------------------------------------ actions
    def _clear_selection(self) -> None:
        self.selection.clear()
        self._refresh()

    def _change_size(self) -> None:
        new_size = int(self.size_var.get())
        if new_size == self.size:
            return
        if self.cages and not messagebox.askyesno("Change size", "Changing the grid size clears all cages. Continue?"):
            self.size_var.set(str(self.size))
            return
        self.reset()

    def _load_sample(self) -> None:
        for puzzle in self.samples:
            if puzzle.name == self.sample_var.get():
                self.set_puzzle(puzzle)
                return
        self._say("Choose a sample puzzle first.")

    def _add_cage(self) -> None:
        cells = sorted(self.selection)
        if not cells:
            self._say("ERROR: select at least one cell first.")
            return
        try:
            target = parse_int(self.target_var.get(), "Target", 1)
        except ValueError as exc:
            self._say(f"ERROR: {exc}")
            return
        op = "" if len(cells) == 1 else OP_CHOICES[self.op_var.get()]
        cage = Cage(op, target, tuple(cells))
        # Check this cage on its own, reusing the same validator as the solvers.
        errors = [e for e in self._cage_errors(cage)]
        if errors:
            self._say("ERROR: " + "\n".join(errors))
            return
        self.cages.append(cage)
        self.selection.clear()
        self.target_var.set("")
        self._refresh()
        self._say(f"Added cage {len(self.cages)}: {cage.label} over {len(cells)} cell(s).")

    def _cage_errors(self, cage: Cage) -> List[str]:
        from core.constraints import cage_tuples
        errors: List[str] = []
        used = {c for other in self.cages for c in other.cells}
        clash = sorted(set(cage.cells) & used)
        if clash:
            errors.append(f"cells {clash} already belong to another cage.")
        if len(cage.cells) > 1 and not cage.is_connected():
            errors.append("the selected cells are not connected (cages must be orthogonally connected).")
        if cage.operation in ("-", "÷") and len(cage.cells) != 2:
            errors.append(f"'{cage.operation}' cages need exactly 2 cells (you selected {len(cage.cells)}).")
        if not errors and not cage_tuples(cage, self.size):
            errors.append(f"impossible cage: no digits 1..{self.size} give {cage.target} with "
                          f"'{cage.operation or 'single cell'}' on {len(cage.cells)} cell(s).")
        return errors

    def _delete_cage(self) -> None:
        sel = self.tree.selection()
        if not sel:
            self._say("Select a cage in the list (or click one of its cells) first.")
            return
        del self.cages[int(sel[0])]
        self._refresh()
        self._say("Cage deleted.")

    def _clear_cages(self) -> None:
        self.cages.clear()
        self._refresh()
        self._say("All cages cleared.")

    def validate(self) -> bool:
        report = validate_puzzle(self.current_puzzle())
        self._say(report.summary())
        return report.ok

    def _use(self) -> None:
        puzzle = self.current_puzzle()
        report = validate_puzzle(puzzle)
        if not report.ok:
            self._say(report.summary())
            messagebox.showerror("Invalid puzzle", report.summary())
            return
        self._say(report.summary() + "\nPuzzle sent to the solver tab.")
        self.on_use(puzzle)

    def _save(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("KenKen puzzle", "*.json")])
        if path:
            try:
                save_puzzle(self.current_puzzle(), path)
                self._say(f"Saved to {path}")
            except OSError as exc:
                messagebox.showerror("Save failed", str(exc))

    def _open(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("KenKen puzzle", "*.json"), ("All files", "*.*")])
        if path:
            try:
                self.set_puzzle(load_puzzle(path))
            except PuzzleFormatError as exc:
                messagebox.showerror("Open failed", str(exc))
