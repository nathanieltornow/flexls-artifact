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
import glob
import os
import subprocess
from pathlib import Path
from typing import Iterable, Literal

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.ticker import FuncFormatter


# ── Palette ──────────────────────────────────────────────────────────────

# Cool hero blue first, then a spread of warm/violet/green baselines and a
# neutral gray, chosen for maximum hue separation and colorblind safety.
COLORS = ["#0077BB", "#EE7733", "#228833", "#CC6677",
          "#AA3377", "#DDCC77", "#8C8C8C"]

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


# ── Fonts ────────────────────────────────────────────────────────────────

# Linux Libertine/Biolinum OTFs from the Nix store; the paper body is set in
# Libertine, so figure text uses Biolinum to match. On machines without this
# store path the serif fallback list below applies unchanged.
_LIBERTINE_CANDIDATES = sorted(
    glob.glob("/nix/store/*-linux-libertine-*/share/fonts/opentype/public"))
_LIBERTINE_DIR = _LIBERTINE_CANDIDATES[-1] if _LIBERTINE_CANDIDATES else ""


def _register_libertine() -> bool:
    """Register every Libertine/Biolinum OTF with matplotlib's font manager.

    Returns True when the fonts are available, in which case the family
    "Linux Biolinum O" is prepended to the rc serif list."""
    if not os.path.isdir(_LIBERTINE_DIR):
        return False
    from matplotlib import font_manager
    for f in sorted(os.listdir(_LIBERTINE_DIR)):
        if f.endswith(".otf"):
            font_manager.fontManager.addfont(os.path.join(_LIBERTINE_DIR, f))
    return True


_HAVE_BIOLINUM = _register_libertine()


# ── RC params ────────────────────────────────────────────────────────────

RC_PARAMS: dict = {
    "axes.prop_cycle": cycler("color", COLORS),

    # Fonts — 7pt matches \footnotesize in LaTeX paper templates; Linux
    # Biolinum first so the figures match the Libertine paper body, with
    # Times/STIX fallbacks where the OTFs are unavailable.
    "font.family": "serif",
    "font.serif": (["Linux Biolinum O"] if _HAVE_BIOLINUM else [])
                  + ["Times New Roman", "Times", "STIXGeneral",
                     "DejaVu Serif"],
    "mathtext.fontset": "stix",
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
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.edgecolor": "#2A2A2A",
    "axes.linewidth": 0.9,
    "xtick.color": "#2A2A2A",
    "ytick.color": "#2A2A2A",
    "axes.labelcolor": "#1A1A1A",
    "text.color": "#1A1A1A",

    # Bars / patches — one dark-gray hairline outline everywhere, thin
    # hatch so filled shapes read as outlined rather than caged.
    "patch.edgecolor": "black",
    "patch.linewidth": 1.2,
    "patch.force_edgecolor": True,
    "patch.antialiased": True,
    "hatch.linewidth": 0.7,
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


def phys_qubits(bbox_n: int, bbox_m: int, d: int) -> int:
    """Physical (data + measure) qubits for a ``bbox_n x bbox_m`` grid of
    distance-``d`` rotated surface-code patches under SHARED-LINE tiling.

    Patches abut with a single shared row/column of separation (pitch ``d+1``
    data sites, no routing corridors), so the whole grid is one rotated-surface
    fabric of ``2*x*y - 1`` qubits over its data-site extent::

        x = bbox_n * (d + 1) - 1
        y = bbox_m * (d + 1) - 1
        phys = 2 * x * y - 1

    A lone 1x1 patch costs ``2 d^2 - 1``; an infinite grid amortizes to
    ``2 (d+1)^2`` per patch. This refines the isolated ``2 (d+1)^2`` per-patch
    norm (Low et al. 2605.30455) by sharing the inter-patch line rather than
    giving every patch its own full border.
    """
    x = bbox_n * (d + 1) - 1
    y = bbox_m * (d + 1) - 1
    return 2 * x * y - 1


def phys_qubits_count(n_patches: int, d: int) -> int:
    """Shared-line physical qubits for ``n_patches`` laid out as a compact
    near-square grid. Use where only a patch COUNT is known (e.g. the FLASQ
    active-volume baseline) so its physical-qubit norm matches the real-bbox
    :func:`phys_qubits` used for rushhour / DASCOT."""
    n = math.isqrt(n_patches)
    if n * n < n_patches:
        n += 1
    m = -(-n_patches // n)  # ceil(n_patches / n)
    return phys_qubits(n, m, d)


def times_formatter() -> FuncFormatter:
    """Tick formatter for ratio axes: 1 -> $1\\times$, 0 -> 0."""
    return FuncFormatter(lambda v, _: "0" if v == 0 else f"${v:g}\\times$")


def ecdf(values: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF. Returns (x, y) sorted; y ranges 1/n .. 1.

    Plot with `ax.plot(*ecdf(latencies))`. For tail emphasis,
    plot `ax.plot(x, 1 - y); ax.set_yscale("log")`.
    """
    x = np.sort(np.asarray(list(values), dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


# What to print for our own system. The internal key stays "RushHour" because
# the generated macro names derive from it; only the rendered label changes,
# so an anonymized figure set is `SYSTEM_NAME=<name> make figures`.
SYSTEM_NAME = os.environ.get("SYSTEM_NAME", "RushHour")


def disp(name: str) -> str:
    """The name to print for a system, as opposed to the key to look it up by."""
    return SYSTEM_NAME if name == "RushHour" else name
