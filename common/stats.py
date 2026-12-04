"""Statistics and CSV helpers for the laboratory reports."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def summarize(values: Sequence[float]) -> dict:
    """Best/mean/median/std/worst summary for a minimisation result series."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0, "best": float("nan"), "mean": float("nan"),
                "median": float("nan"), "std": float("nan"),
                "worst": float("nan")}
    return {
        "n": int(arr.size),
        "best": float(arr.min()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "worst": float(arr.max()),
    }


def write_csv(path: str | Path, rows: Iterable[dict], fieldnames: Sequence[str] | None = None) -> None:
    """Write a list of dictionaries to CSV (UTF-8 with BOM for Excel)."""
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", newline="", encoding="utf-8-sig") as fh:
                csv.DictWriter(fh, fieldnames=fieldnames).writeheader()
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def fmt(value: float, digits: int = 4) -> str:
    """Compact human-readable number for Markdown tables."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if value == 0:
        return "0"
    av = abs(value)
    if av >= 1e4 or av < 1e-3:
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Build a GitHub-flavoured Markdown table."""
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)
