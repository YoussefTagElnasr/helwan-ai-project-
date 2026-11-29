"""GridView: a Tkinter canvas that draws a KenKen grid.

It draws cage borders (thick lines), the target+operation label in each cage's top-left cell,
digits, per-cell highlight colours, and an optional editor selection. It knows nothing about
solvers; callers hand it a puzzle, a grid of values and a ``{cell: colour}`` overlay.
"""
from __future__ import annotations

import tkinter as tk
from typing import Dict, Optional, Sequence, Set, Tuple

from gui import theme
from models.puzzle import Puzzle

Cell = Tuple[int, int]


class GridView(tk.Canvas):
    def __init__(self, master, canvas_size: int = 500, **kwargs) -> None:
        super().__init__(master, width=canvas_size, height=canvas_size, bg=theme.CARD,
                         highlightthickness=1, highlightbackground=theme.BORDER, **kwargs)
        self.canvas_size = canvas_size
        self.pad = 14
        self.size = 0
        self.puzzle: Optional[Puzzle] = None
        self.values: Optional[Sequence[Sequence[int]]] = None
        self.fills: Dict[Cell, str] = {}
        self.selection: Set[Cell] = set()
        self.value_color: Dict[Cell, str] = {}
        self.tint_cages = False             # editor: pastel colour per cage
        self.show_uncaged = False           # editor: grey out cells without a cage

    # ------------------------------------------------------------------ state
    def set_puzzle(self, puzzle: Optional[Puzzle], redraw: bool = True) -> None:
        self.puzzle = puzzle
        self.size = puzzle.size if puzzle else 0
        if redraw:
            self.redraw()

    def set_state(self, values: Optional[Sequence[Sequence[int]]] = None,
                  fills: Optional[Dict[Cell, str]] = None, selection: Optional[Set[Cell]] = None,
                  value_color: Optional[Dict[Cell, str]] = None) -> None:
        self.values = values
        self.fills = fills or {}
        if selection is not None:
            self.selection = selection
        self.value_color = value_color or {}
        self.redraw()

    # ------------------------------------------------------------------ geometry
    @property
    def cell_px(self) -> float:
        return (self.canvas_size - 2 * self.pad) / max(self.size, 1)

    def cell_at(self, x: float, y: float) -> Optional[Cell]:
        if not self.size:
            return None
        c = int((x - self.pad) // self.cell_px)
        r = int((y - self.pad) // self.cell_px)
        if 0 <= r < self.size and 0 <= c < self.size and x >= self.pad and y >= self.pad:
            return (r, c)
        return None

    # ------------------------------------------------------------------ drawing
    def redraw(self) -> None:
        self.delete("all")
        puzzle, n = self.puzzle, self.size
        if not puzzle or not n:
            return
        px, pad = self.cell_px, self.pad
        cage_of = puzzle.cell_to_cage()

        def x0(c: int) -> float:
            return pad + c * px

        # 1) cell backgrounds
        for r in range(n):
            for c in range(n):
                cell = (r, c)
                if cell in self.selection:
                    fill = theme.SELECT_FILL
                elif cell in self.fills:
                    fill = self.fills[cell]
                elif cell not in cage_of and self.show_uncaged:
                    fill = theme.UNCAGED_FILL
                elif self.tint_cages and cell in cage_of:
                    fill = theme.CAGE_TINTS[cage_of[cell] % len(theme.CAGE_TINTS)]
                else:
                    fill = theme.CARD
                self.create_rectangle(x0(c), x0(r), x0(c + 1), x0(r + 1), fill=fill, outline=theme.GRID_LINE)

        # 2) thick cage borders wherever the neighbouring cell is in a different cage
        for (r, c), ci in cage_of.items():
            left, right, top, bottom = x0(c), x0(c + 1), x0(r), x0(r + 1)
            if cage_of.get((r - 1, c)) != ci:
                self.create_line(left, top, right, top, width=3, fill=theme.CAGE_LINE, capstyle="projecting")
            if cage_of.get((r + 1, c)) != ci:
                self.create_line(left, bottom, right, bottom, width=3, fill=theme.CAGE_LINE, capstyle="projecting")
            if cage_of.get((r, c - 1)) != ci:
                self.create_line(left, top, left, bottom, width=3, fill=theme.CAGE_LINE, capstyle="projecting")
            if cage_of.get((r, c + 1)) != ci:
                self.create_line(right, top, right, bottom, width=3, fill=theme.CAGE_LINE, capstyle="projecting")

        # 3) selection outline
        for (r, c) in self.selection:
            self.create_rectangle(x0(c) + 3, x0(r) + 3, x0(c + 1) - 3, x0(r + 1) - 3, outline=theme.ACCENT, width=2)

        # 4) cage labels in the top-left cell of each cage
        label_font = (theme.FONT, max(9, int(px * 0.17)), "bold")
        for cage in puzzle.cages:
            if cage.cells:
                r, c = cage.cells[0]
                if 0 <= r < n and 0 <= c < n:
                    self.create_text(x0(c) + 6, x0(r) + 4, text=cage.label, anchor="nw",
                                     font=label_font, fill=theme.TEXT)

        # 5) digits
        if self.values:
            value_font = (theme.FONT, max(14, int(px * 0.42)), "bold")
            for r in range(n):
                for c in range(n):
                    v = self.values[r][c]
                    if v:
                        self.create_text(x0(c) + px / 2, x0(r) + px / 2 + px * 0.08, text=str(v), font=value_font,
                                         fill=self.value_color.get((r, c), theme.TEXT))
