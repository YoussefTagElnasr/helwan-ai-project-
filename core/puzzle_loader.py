"""Load / save puzzles as JSON and access the bundled sample puzzles.

JSON format::

    {"name": "...", "size": 4,
     "cages": [{"op": "+", "target": 3, "cells": [[0,0],[0,1]]}, ...],
     "solution": [[...], ...]}          # optional

Loading returns a Puzzle; call ``validate_puzzle`` to check it before solving.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from models.cage import Cage
from models.puzzle import Puzzle

SAMPLES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sample_puzzles.json")


class PuzzleFormatError(ValueError):
    """Raised for malformed puzzle files (message is safe to show to the user)."""


def puzzle_to_dict(puzzle: Puzzle) -> Dict[str, Any]:
    data: Dict[str, Any] = {"name": puzzle.name, "size": puzzle.size, "cages": [c.to_dict() for c in puzzle.cages]}
    if puzzle.solution:
        data["solution"] = [list(r) for r in puzzle.solution]
    return data


def puzzle_from_dict(data: Dict[str, Any]) -> Puzzle:
    try:
        size = int(data["size"])
        cages = [Cage.from_dict(c) for c in data["cages"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise PuzzleFormatError(f"Invalid puzzle data: {exc!r}") from exc
    return Puzzle(size, cages, str(data.get("name", "")), data.get("solution"))


def save_puzzle(puzzle: Puzzle, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(puzzle_to_dict(puzzle), fh, ensure_ascii=False, indent=2)


def load_puzzle(path: str) -> Puzzle:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return puzzle_from_dict(json.load(fh))
    except (OSError, json.JSONDecodeError) as exc:
        raise PuzzleFormatError(f"Cannot read '{path}': {exc}") from exc


def load_samples(path: str = SAMPLES_PATH) -> List[Puzzle]:
    """The bundled sample puzzles (3x3, 4x4, 5x5, 6x6), each with a verified solution."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return [puzzle_from_dict(d) for d in json.load(fh)]
    except (OSError, json.JSONDecodeError) as exc:
        raise PuzzleFormatError(f"Cannot read sample puzzles: {exc}") from exc
