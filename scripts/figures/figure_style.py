#!/usr/bin/env python3
"""Shared IEEE figure dimensions, typography, and restrained academic palette."""
from __future__ import annotations

from cycler import cycler
import matplotlib.pyplot as plt


SINGLE_COLUMN_WIDTH_IN = 3.50
DOUBLE_COLUMN_WIDTH_IN = 7.16
SINGLE_PANEL_HEIGHT_IN = 5.05
TWO_PANEL_HEIGHT_IN = 2.55
THREE_PANEL_HEIGHT_IN = 2.35
RASTER_DPI = 600

# Muted, print-friendly colors selected to remain distinct without black or
# heavily saturated/dark data marks. Medium slate is retained for text so the
# figures remain legible when printed at final IEEE size.
PALETTE = {
    "text": "#526777",
    "axis": "#7E91A1",
    "grid": "#D9E2E8",
    "light": "#EEF3F6",
    "blue": "#78A6C8",
    "blue_line": "#5F8FB5",
    "teal": "#72ADA4",
    "teal_line": "#55958D",
    "green": "#8AAF8D",
    "amber": "#D9B06C",
    "ochre": "#B99358",
    "coral": "#CE8A82",
    "lavender": "#9D9AC2",
    "slate": "#9AAAB6",
    "white": "#FFFFFF",
    "panel": "#FAFCFD",
}

DATA_COLOR_KEYS = (
    "blue", "blue_line", "teal", "teal_line", "green", "amber",
    "ochre", "coral", "lavender", "slate",
)


def _display_luminance(color: str) -> float:
    value = color.removeprefix("#")
    if len(value) != 6:
        raise RuntimeError(f"academic palette color is not six-digit hexadecimal: {color}")
    red, green, blue = (int(value[index:index + 2], 16) / 255 for index in (0, 2, 4))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def validate_academic_palette() -> None:
    if len(set(PALETTE.values())) != len(PALETTE):
        raise RuntimeError("academic figure palette contains duplicate colors")
    for key in DATA_COLOR_KEYS:
        luminance = _display_luminance(PALETTE[key])
        if luminance < 0.50:
            raise RuntimeError(f"academic data color is too dark: {key}={PALETTE[key]}")
    text_luminance = _display_luminance(PALETTE["text"])
    if not 0.30 <= text_luminance <= 0.50:
        raise RuntimeError("figure text must remain medium slate for print readability")


def expected_raster_size(panel_count: int) -> tuple[int, int]:
    if panel_count == 1:
        width, height = SINGLE_COLUMN_WIDTH_IN, SINGLE_PANEL_HEIGHT_IN
    elif panel_count == 2:
        width, height = DOUBLE_COLUMN_WIDTH_IN, TWO_PANEL_HEIGHT_IN
    elif panel_count == 3:
        width, height = DOUBLE_COLUMN_WIDTH_IN, THREE_PANEL_HEIGHT_IN
    else:
        raise RuntimeError(f"no registered page geometry for {panel_count} figure panels")
    return round(width * RASTER_DPI), round(height * RASTER_DPI)


def configure_academic_style(*, compact: bool = False) -> None:
    base = 7.2 if compact else 7.5
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": base,
            "font.weight": "normal",
            "text.color": PALETTE["text"],
            "axes.titlesize": 8.2 if compact else 8.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.4 if compact else 7.8,
            "axes.labelcolor": PALETTE["text"],
            "axes.edgecolor": PALETTE["axis"],
            "axes.linewidth": 0.75,
            "axes.facecolor": PALETTE["white"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(
                color=[
                    PALETTE["blue_line"],
                    PALETTE["teal_line"],
                    PALETTE["amber"],
                    PALETTE["coral"],
                    PALETTE["lavender"],
                ]
            ),
            "xtick.labelsize": 6.6 if compact else 7.0,
            "ytick.labelsize": 6.6 if compact else 7.0,
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 6.7,
            "legend.labelcolor": PALETTE["text"],
            "lines.linewidth": 1.25,
            "lines.markersize": 3.8,
            "patch.edgecolor": PALETTE["white"],
            "patch.linewidth": 0.45,
            "figure.facecolor": PALETTE["white"],
            "figure.dpi": 160,
            "savefig.dpi": RASTER_DPI,
            "savefig.facecolor": PALETTE["white"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def polish_axes(*axes: plt.Axes, grid_axis: str = "y") -> None:
    for axis in axes:
        axis.grid(axis=grid_axis, color=PALETTE["grid"], linewidth=0.6, alpha=0.9)
        axis.set_axisbelow(True)
        axis.tick_params(colors=PALETTE["text"], width=0.7, length=3.0)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color(PALETTE["axis"])
            axis.spines[spine].set_linewidth(0.75)


validate_academic_palette()
