"""
Publication-quality plotting style for interview portfolio.

Provides a clean, professional theme inspired by institutional research reports.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
from typing import Optional

# Professional color palette
JPM_COLORS = {
    "navy": "#003A70",
    "blue": "#0072CE",
    "light_blue": "#68ACE5",
    "green": "#00843D",
    "orange": "#FF8200",
    "red": "#C8102E",
    "gray": "#63666A",
    "light_gray": "#A7A8AA",
    "dark": "#1D1D1D",
    "gold": "#B8860B",
}

# Ordered list for multi-series plots
COLOR_CYCLE = [
    JPM_COLORS["navy"],
    JPM_COLORS["red"],
    JPM_COLORS["green"],
    JPM_COLORS["orange"],
    JPM_COLORS["blue"],
    JPM_COLORS["gold"],
    JPM_COLORS["gray"],
    JPM_COLORS["light_blue"],
]


def set_jpm_style() -> None:
    """Apply institutional-quality plotting defaults globally."""
    plt.rcParams.update({
        # Figure
        "figure.figsize": (10, 6),
        "figure.dpi": 100,
        "figure.facecolor": "white",
        "figure.edgecolor": "white",
        # Font
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        # Axes
        "axes.facecolor": "white",
        "axes.edgecolor": JPM_COLORS["gray"],
        "axes.linewidth": 0.8,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelcolor": JPM_COLORS["dark"],
        "axes.prop_cycle": mpl.cycler(color=COLOR_CYCLE),
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        # Grid
        "grid.color": "#E5E5E5",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.8,
        # Ticks
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.color": JPM_COLORS["gray"],
        "ytick.color": JPM_COLORS["gray"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        # Legend
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#E5E5E5",
        "legend.fontsize": 10,
        # Lines
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        # Savefig
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def format_bps_axis(ax, axis: str = "y") -> None:
    """Format an axis to show values in basis points."""
    if axis == "y":
        ax.yaxis.set_major_formatter(
            mpl.ticker.FuncFormatter(lambda x, _: f"{x:.0f}")
        )
        ax.set_ylabel(ax.get_ylabel() + " (bps)" if ax.get_ylabel() else "bps")
    else:
        ax.xaxis.set_major_formatter(
            mpl.ticker.FuncFormatter(lambda x, _: f"{x:.0f}")
        )


def format_pct_axis(ax, axis: str = "y", decimals: int = 2) -> None:
    """Format an axis to show values as percentages."""
    fmt_str = f"{{x:.{decimals}f}}%"
    if axis == "y":
        ax.yaxis.set_major_formatter(
            mpl.ticker.FuncFormatter(lambda x, _: f"{x:.{decimals}f}%")
        )
    else:
        ax.xaxis.set_major_formatter(
            mpl.ticker.FuncFormatter(lambda x, _: f"{x:.{decimals}f}%")
        )


def format_currency_axis(ax, axis: str = "y") -> None:
    """Format an axis to show values as currency (USD)."""
    if axis == "y":
        ax.yaxis.set_major_formatter(
            mpl.ticker.FuncFormatter(lambda x, _: f"${x:,.0f}")
        )


def add_source_label(ax, text: str = "Source: FRED, Treasury.gov") -> None:
    """Add a subtle source label to the bottom-right of a plot."""
    ax.annotate(
        text,
        xy=(1, 0),
        xycoords="axes fraction",
        fontsize=8,
        color=JPM_COLORS["light_gray"],
        ha="right",
        va="top",
        xytext=(0, -25),
        textcoords="offset points",
    )
