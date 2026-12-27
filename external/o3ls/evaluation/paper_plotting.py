"""Publication plotting helpers — drop-in module for paper figures.

Usage:

    from paper_plotting import (
        setup, figsize, save,
        COLORS, HATCHES, despine, respine,
        direction_indicator, value_labels,
        gmean, ecdf,
    )

    setup(latex=True)
    fig, ax = plt.subplots(figsize=figsize("double-column"))
    ax.plot(x, y, color=COLORS[0])
    save(fig, "my-figure")

LaTeX side: include with bare \\includegraphics{my-figure} — no width=.
constrained_layout already sized everything to the column width.
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Iterable, Literal

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler


# ── Palette ──────────────────────────────────────────────────────────────

# Tol qualitative — colorblind-safe, print-safe.
COLORS = ["#4477AA", "#EE6677", "#228833", "#CCBB44",
          "#66CCEE", "#AA3377", "#BBBBBB"]

# Dense hatch patterns — sparse ones disappear in slim paper figures.
HATCHES = ["//", "\\\\", "---", "oo", "..", "xx", "++"]


# ── Sizes ────────────────────────────────────────────────────────────────

PRESETS: dict[str, tuple[float, float]] = {
    "double-column":      (180, 45),
    "double-column-tall": (180, 70),
    "single-column":      (85, 55),
    "single-column-tall": (85, 85),
    "slide":              (254, 143),
}

Preset = Literal[
    "double-column", "double-column-tall",
    "single-column", "single-column-tall", "slide",
]


def figsize(preset: Preset, scale_h: float = 1.0) -> tuple[float, float]:
    """Return (w, h) in inches for a named preset. scale_h stretches height."""
    w_mm, h_mm = PRESETS[preset]
    return (w_mm / 25.4, h_mm * scale_h / 25.4)


# ── RC params ────────────────────────────────────────────────────────────

RC_PARAMS: dict = {
    "axes.prop_cycle": cycler("color", COLORS),

    # Fonts — 7pt matches \footnotesize in LaTeX paper templates.
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "axes.titleweight": "bold",
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 8,

    # Embed fonts in PDF/PS (Type 42 = TrueType, allows reviewer text search).
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    # Layout: constrained_layout fits axes + labels + colorbars inside figsize.
    # Save with pad_inches=0; include in LaTeX with bare \includegraphics{}.
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,

    # Lines / markers.
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",

    # Grid: y only, faint.
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.grid.which": "major",
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,

    # Spines: top + right off (minimal ink). respine(ax, ("right",)) for twinx.
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": True,
    "axes.spines.bottom": True,

    # Bars / patches.
    "patch.edgecolor": "black",
    "patch.linewidth": 0.7,
    "patch.antialiased": True,
    "hatch.linewidth": 0.8,
    "hatch.color": "black",

    # Ticks: outward, short.
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,

    # Save: no bbox tightening — constrained_layout already did the work.
    # bbox_inches="tight" would crop the saved size below the requested figsize
    # and break the LaTeX-side font calibration.
    "savefig.dpi": 400,
    "savefig.pad_inches": 0.0,
}

LATEX_OVERRIDES: dict = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "mathtext.fontset": "cm",
}


def setup(latex: bool = False) -> None:
    """Apply RC params globally. Call once at the top of a plotting script."""
    plt.rcParams.update(RC_PARAMS)
    if latex:
        plt.rcParams.update(LATEX_OVERRIDES)


# ── Save ─────────────────────────────────────────────────────────────────

def _git_sha() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2,
        )
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def save(fig, name: str, *,
         fmts: Iterable[str] = ("pdf", "png"),
         outdir: str | Path | None = None,
         close: bool = True) -> None:
    """Save fig as <outdir>/<name>.<fmt> for each fmt.

    PDFs embed Creator=git:<sha> and Title=<name> — `pdfinfo` on the file
    tells you which commit produced it. Default outdir is $FIG_DIR or
    `figures/`.
    """
    outdir = Path(outdir or os.environ.get("FIG_DIR", "figures"))
    outdir.mkdir(parents=True, exist_ok=True)
    sha = _git_sha()
    metadata = {
        "Title": name,
        "Creator": f"git:{sha}" if sha else "matplotlib",
    }
    for fmt in fmts:
        kwargs: dict = {}
        if fmt == "pdf":
            kwargs["metadata"] = metadata
        fig.savefig(outdir / f"{name}.{fmt}", **kwargs)
    if close:
        plt.close(fig)


# ── Spines ───────────────────────────────────────────────────────────────

def despine(ax, sides: Iterable[str] = ("top", "right")) -> None:
    """Hide spines. Default RC already hides top+right; use this when you've
    overridden the RC or want to hide more."""
    for s in sides:
        ax.spines[s].set_visible(False)


def respine(ax, sides: Iterable[str]) -> None:
    """Re-show spines hidden by RC defaults — e.g., the right spine on a
    twinx axis: respine(ax2, ("right",))."""
    for s in sides:
        ax.spines[s].set_visible(True)


# ── Annotations ──────────────────────────────────────────────────────────

def direction_indicator(ax, direction: Literal["up", "down"] = "up",
                        label: str = "better") -> None:
    """Add an arrow + label alongside the y-axis showing which way is good."""
    arrow = r"$\uparrow$" if direction == "up" else r"$\downarrow$"
    ax.text(-0.08, 1.0, f"{arrow} {label}", transform=ax.transAxes,
            fontsize=6, color="gray", ha="right", va="top", rotation=90)


def value_labels(ax, *, fmt: str = "{:.1f}", pad: float = 1.5) -> None:
    """Print bar heights above bars. pad is in points. clip_on=False so the
    label doesn't get cropped at the top of the axes."""
    for bar in ax.patches:
        h = bar.get_height()
        if h == 0:
            continue
        ax.annotate(fmt.format(h),
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, pad), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6, clip_on=False)


# ── Stats ────────────────────────────────────────────────────────────────

def gmean(values: Iterable[float]) -> float:
    """Geometric mean. The right summary stat for speedups, ratios, factors —
    arithmetic mean is biased by large outliers."""
    vs = [v for v in values if v > 0]
    if not vs:
        return float("nan")
    return math.exp(sum(math.log(v) for v in vs) / len(vs))


def ecdf(values: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF. Returns (x, y) sorted; y ranges 1/n .. 1.

    Plot with `ax.plot(*ecdf(latencies))`. For tail emphasis,
    plot `ax.plot(x, 1 - y); ax.set_yscale("log")`.
    """
    x = np.sort(np.asarray(list(values), dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y
