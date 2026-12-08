#!/usr/bin/env python3
"""Build the verified audit-extension figure from authoritative JSON/CSV."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

from farc_r5.paths import repository_root
import sys

import matplotlib.pyplot as plt
import numpy as np


ROOT = repository_root()
RESULTS = ROOT / "results"
OUT = ROOT / "outputs" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_registry import figure_spec, validate_panel_titles
from figure_style import (
    DOUBLE_COLUMN_WIDTH_IN,
    PALETTE,
    RASTER_DPI,
    THREE_PANEL_HEIGHT_IN,
    configure_academic_style,
    polish_axes,
)


FIGURE_KEY = "verified_extensions"


def main() -> None:
    global RESULTS, OUT
    parser = argparse.ArgumentParser(description="Regenerate Figure 6 from the statistical-unit, Holm, and UConn audits.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()
    RESULTS = args.results_dir.resolve()
    OUT = args.output_dir.resolve()
    pseudo = json.loads(
        (RESULTS / "controlled_extensions_v1_1/positive_gates.json").read_text()
    )["pseudo_replication"]
    holm = json.loads((RESULTS / "holm_v2/positive_gates.json").read_text())
    uconn_cal = json.loads(
        (RESULTS / "real_data_v1/uconn_policy_calibration_v1_1/calibration_summary.json").read_text()
    )
    uconn_locked = json.loads(
        (RESULTS / "real_data_v1/uconn_locked_evaluation_v1/locked_summary.json").read_text()
    )

    configure_academic_style(compact=True)
    colors = PALETTE
    fig, axes = plt.subplots(
        1, 3, figsize=(DOUBLE_COLUMN_WIDTH_IN, THREE_PANEL_HEIGHT_IN),
        layout="constrained",
    )

    ax = axes[0]
    rates = [pseudo["asset_false_authorization_rate"], pseudo["record_false_authorization_rate"]]
    bars = ax.bar([0, 1], np.array(rates) * 100, color=[colors["green"], colors["coral"]], width=0.62)
    ax.axhline(5, color=colors["axis"], linestyle="--", linewidth=1)
    ax.set_xticks([0, 1], ["40 assets", "2,000 repeated\nrecords"])
    ax.set_ylabel("False authorization (%)")
    ax.set_ylim(0, 34)
    ax.set_title("(a) Statistical unit", loc="left", pad=4)
    for bar, value in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{100*value:.2f}", ha="center", va="bottom")
    ax.text(0.5, 32.7, f"Excess: {100*pseudo['paired_excess_rate']:.2f} pp", ha="center", va="top", color=colors["coral"], fontsize=6.4)
    ax.text(1.32, 5.7, "5% target", ha="right", va="bottom", fontsize=6.2, color=colors["axis"])

    ax = axes[1]
    gains = [
        100 * holm["safe_differences"]["active_cell_fraction"]["mean_difference"],
        100 * holm["safe_differences"]["mean_max_retention_all_cells"]["mean_difference"],
    ]
    bars = ax.bar([0, 1], gains, color=[colors["blue"], colors["amber"]], width=0.62)
    ax.axhline(0, color=colors["axis"], linewidth=0.8)
    ax.set_xticks([0, 1], ["Active-cell\nfraction", "Maximum\nretention"])
    ax.set_ylabel("Holm gain (pp)")
    ax.set_ylim(0, 1.45)
    ax.set_title("(b) Structured multiplicity", loc="left", pad=4)
    for bar, value in zip(bars, gains):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"+{value:.3f}", ha="center", va="bottom")
    unsafe = holm["unsafe"]["unsafe_boundary"]
    ax.text(0.5, 0.08, f"FWER {100*unsafe['point_estimate']:.3f}%\nCP95 {100*unsafe['cp95_upper']:.3f}%", ha="center", va="bottom", fontsize=6.1, color=colors["text"], bbox={"facecolor": colors["panel"], "edgecolor": "none", "alpha": 0.92, "pad": 1.2})

    ax = axes[2]
    uppers = [uconn_cal["cp95_one_sided_upper"], uconn_locked["enhanced_cp95_one_sided_upper"]]
    bars = ax.bar([0, 1], np.array(uppers) * 100, color=[colors["blue"], colors["teal"]], width=0.62)
    ax.axhline(20, color=colors["coral"], linestyle="--", linewidth=1, label="20% risk target")
    ax.set_xticks([0, 1], [
        f"Policy calibration\n{uconn_cal['failures']}/{uconn_cal['physical_cells']} failures",
        f"Locked evaluation\n{uconn_locked['enhanced_failures']}/{uconn_locked['physical_cells']} failures",
    ])
    ax.set_ylabel("CP95 upper risk (%)")
    ax.set_ylim(0, 23)
    ax.set_title("(c) UConn certificate", loc="left", pad=4)
    for bar, value in zip(bars, uppers):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{100*value:.2f}", ha="center", va="bottom")
    ax.legend(frameon=False, loc="upper left", fontsize=6.3)

    polish_axes(*axes)
    spec = figure_spec(FIGURE_KEY)
    titles = [axis.get_title(loc="left") or axis.get_title() for axis in fig.axes]
    validate_panel_titles(FIGURE_KEY, titles)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{spec.stem}.png", dpi=RASTER_DPI)
    fig.savefig(OUT / f"{spec.stem}.pdf")


if __name__ == "__main__":
    main()
