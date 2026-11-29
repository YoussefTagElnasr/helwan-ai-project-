"""Colours, fonts and ttk styling shared by every GUI module."""
from __future__ import annotations

from tkinter import ttk

BG = "#F3F5F9"
CARD = "#FFFFFF"
TEXT = "#1F2937"
MUTED = "#6B7280"
ACCENT = "#2F5BEA"
ACCENT_DARK = "#2347BA"
BORDER = "#D5DAE3"
GRID_LINE = "#CBD2DD"
CAGE_LINE = "#111827"

OK_FILL = "#D8F3DC"          # assignment / solved
BAD_FILL = "#F8D4D4"         # backtrack / conflict
WARN_FILL = "#FDE8C8"        # violated cage
FOCUS_FILL = "#FFF6C7"       # cage currently evaluated
SELECT_FILL = "#CFE0FF"      # editor selection
UNCAGED_FILL = "#E9ECF2"

# Colour-blind-safe series colours (consistent across all charts).
SERIES = {"bt": "#4E79A7", "ga": "#F28E2B", "ma": "#59A14F"}

CAGE_TINTS = ["#FDF2F2", "#F0F7FF", "#F2FBF3", "#FFF8E6", "#F6F1FF", "#EEFBFA", "#FFF1F7", "#F5F7EA"]

FONT = "Segoe UI"


def apply_style(root) -> ttk.Style:
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:                                    # pragma: no cover - theme always exists
        pass
    root.configure(bg=BG)
    style.configure(".", background=BG, foreground=TEXT, font=(FONT, 10))
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD, relief="flat")
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Card.TLabel", background=CARD)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Title.TLabel", font=(FONT, 20, "bold"), foreground=TEXT)
    style.configure("Heading.TLabel", font=(FONT, 11, "bold"))
    style.configure("Status.TLabel", font=(FONT, 12, "bold"), background=CARD)
    style.configure("TLabelframe", background=CARD, bordercolor=BORDER)
    style.configure("TLabelframe.Label", background=CARD, foreground=TEXT, font=(FONT, 10, "bold"))
    style.configure("TButton", padding=(10, 5), background="#E7EBF3", bordercolor=BORDER)
    style.map("TButton", background=[("active", "#DCE2EE"), ("disabled", "#EEF0F4")])
    style.configure("Accent.TButton", background=ACCENT, foreground="white", font=(FONT, 10, "bold"))
    style.map("Accent.TButton", background=[("active", ACCENT_DARK), ("disabled", "#A9B8EE")],
              foreground=[("disabled", "#F0F3FF")])
    style.configure("TNotebook", background=BG, borderwidth=0)
    style.configure("TNotebook.Tab", padding=(18, 8), font=(FONT, 10, "bold"))
    style.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
    style.configure("TRadiobutton", background=CARD)
    style.configure("TCheckbutton", background=CARD)
    style.configure("Treeview", rowheight=26, fieldbackground=CARD, background=CARD, bordercolor=BORDER)
    style.configure("Treeview.Heading", font=(FONT, 10, "bold"), background="#E7EBF3")
    return style
