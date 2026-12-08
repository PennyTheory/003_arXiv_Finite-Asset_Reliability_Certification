from __future__ import annotations

from pathlib import Path
import argparse

from farc_r5.paths import repository_root
import subprocess
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from figure_registry import FIGURE_KEYS, figure_spec, validate_panel_titles
from figure_style import (
    DOUBLE_COLUMN_WIDTH_IN,
    PALETTE,
    SINGLE_COLUMN_WIDTH_IN,
    SINGLE_PANEL_HEIGHT_IN,
    TWO_PANEL_HEIGHT_IN,
    configure_academic_style,
    polish_axes,
)


ROOT = repository_root()
RESULTS = ROOT / "results"
OUTPUT = ROOT / "outputs" / "figures"
AUDIT_FIGURE_GENERATOR = ROOT / "scripts" / "figures" / "generate_audit_extension_figure.py"

COLORS = PALETTE


def configure() -> None:
    configure_academic_style()


def save(fig: plt.Figure, figure_key: str) -> None:
    spec = figure_spec(figure_key)
    titles = [axis.get_title(loc="left") or axis.get_title() for axis in fig.axes]
    validate_panel_titles(figure_key, titles)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{spec.stem}.pdf")
    fig.savefig(OUTPUT / f"{spec.stem}.png")
    plt.close(fig)


def workflow() -> None:
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH_IN, SINGLE_PANEL_HEIGHT_IN))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.010, top=0.990)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(y: float, title: str, subtitle: str, *, fill: str = COLORS["white"], edge: str = COLORS["blue_line"],
            title_color: str = COLORS["text"], height: float = 0.105) -> None:
        patch = FancyBboxPatch(
            (0.07, y - height / 2),
            0.86,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.01",
            facecolor=fill,
            edgecolor=edge,
            linewidth=0.8,
        )
        ax.add_patch(patch)
        ax.text(0.11, y + 0.023, title, weight="bold", color=title_color, va="center", fontsize=7.2)
        ax.text(0.11, y - 0.023, subtitle, color=title_color, va="center", fontsize=5.9, linespacing=1.12)

    def down(y_top: float, y_bottom: float) -> None:
        ax.annotate(
            "",
            xy=(0.50, y_bottom),
            xytext=(0.50, y_top),
            arrowprops={"arrowstyle": "-|>", "color": COLORS["axis"], "lw": 0.85},
        )

    box(0.945, "1  Freeze the deployable claim",
        "physical asset + landmark | action/fallback + loss\n"
        "risk target + confidence budget + policy family",
        fill=COLORS["blue_line"], title_color=COLORS["white"])
    down(0.895, 0.858)
    box(0.812, "2  Isolate physical-unit roles",
        "fit/development | policy calibration\ncost role | locked evaluation",
        fill=COLORS["light"])
    down(0.762, 0.725)
    box(0.679, "3  Domain-adaptive prediction modules",
        "ridge forecasts: HAIRLAB | UConn | RH20T\n"
        "successor: anchor | enhancement\nconcatenation | gated fusion",
        height=0.115)
    down(0.629, 0.592)
    box(0.546, "4  Shared role-isolated adaptation",
        "fit local parameters + select permitted candidate\n"
        "independent calibration -> certify, fallback, or stop",
        fill=COLORS["light"], height=0.115)
    down(0.496, 0.459)

    box(0.382, "5  Unified FAR-C decision model",
        "action-risk certificates -> executable lattice\n"
        "+ observability gate + consequence gate\n-> certify or typed stop",
        fill=COLORS["panel"], height=0.142)
    down(0.307, 0.272)

    diamond = plt.Polygon(
        [[0.50, 0.268], [0.76, 0.222], [0.50, 0.176], [0.24, 0.222]],
        closed=True, facecolor=COLORS["white"], edgecolor=COLORS["blue_line"], linewidth=0.9,
    )
    ax.add_patch(diamond)
    ax.text(0.50, 0.222, "All registered gates pass?", ha="center", va="center", fontsize=6.8, weight="bold")

    ax.annotate("", xy=(0.25, 0.140), xytext=(0.38, 0.198),
                arrowprops={"arrowstyle": "-|>", "color": COLORS["coral"], "lw": 1.0})
    ax.annotate("", xy=(0.75, 0.140), xytext=(0.62, 0.198),
                arrowprops={"arrowstyle": "-|>", "color": COLORS["green"], "lw": 1.0})
    ax.text(0.315, 0.169, "NO", color=COLORS["coral"], fontsize=6.3, weight="bold")
    ax.text(0.675, 0.169, "YES", color=COLORS["green"], fontsize=6.3, weight="bold")

    for x, color, title, lines in (
        (0.035, COLORS["coral"], "STOP before\noutcome reveal",
         "diagnose representation, assets,\nerrors, and consequence\n-> next evidence plan"),
        (0.520, COLORS["green"], "Certify frozen\naction",
         "open locked outcomes\n-> asset-level certificate\n+ realized audit"),
    ):
        patch = FancyBboxPatch(
            (x, 0.012), 0.445, 0.128,
            boxstyle="round,pad=0.008,rounding_size=0.01",
            facecolor=COLORS["white"], edgecolor=color, linewidth=0.9,
        )
        ax.add_patch(patch)
        ax.text(x + 0.018, 0.113, title, color=color, fontsize=5.8, weight="bold", va="center", linespacing=1.0)
        ax.text(x + 0.018, 0.052, lines, fontsize=5.2, va="center", linespacing=1.10)
    save(fig, "workflow")


def information_frontier() -> None:
    frame = pd.read_csv(RESULTS / "controlled_factorial_v2" / "cell_certificates.csv")
    score = (
        frame["horizon"].eq(128).astype(int)
        + frame["sampling_points"].eq(64).astype(int)
        + frame["noise_sd"].eq(0.05).astype(int)
        + frame["replications"].eq(4).astype(int)
        + frame["dropout"].eq(0.0).astype(int)
        + frame["shift"].eq("matched").astype(int)
    )
    frame = frame.assign(information_score=score)
    fig, axes = plt.subplots(
        1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, TWO_PANEL_HEIGHT_IN),
        sharex=True, sharey=True, layout="constrained",
    )
    rng = np.random.default_rng(13013)
    for ax, column, title, color, mean_color in (
        (axes[0], "raw_safe_retention", "(a) Raw policy", COLORS["amber"], COLORS["ochre"]),
        (axes[1], "operational_safe_retention", "(b) Executable policy", COLORS["teal"], COLORS["teal_line"]),
    ):
        jitter = rng.uniform(-0.10, 0.10, len(frame))
        ax.scatter(frame["information_score"] + jitter, frame[column], s=18, alpha=0.62, color=color, edgecolor="none")
        grouped = frame.groupby("information_score")[column].mean()
        ax.plot(grouped.index, grouped.values, color=mean_color, marker="o", lw=1.5, ms=4.0, label="Grouped mean")
        ax.set_ylabel("Certified retention")
        ax.set_ylim(-0.04, 1.05)
        ax.set_title(title, loc="left", pad=4)
    axes[1].set_ylabel("")
    for ax in axes:
        ax.set_xlabel("Information score")
    axes[0].text(0.02, 0.05, "15/192 violations", transform=axes[0].transAxes, color=COLORS["coral"], weight="bold", fontsize=7.0)
    axes[1].text(0.02, 0.05, "0/192; 30/64 active", transform=axes[1].transAxes, color=COLORS["green"], weight="bold", fontsize=7.0)
    polish_axes(*axes)
    save(fig, "information_frontier")


def false_authorization() -> None:
    selection = pd.read_csv(RESULTS / "method_comparison_v2" / "selection_comparison.csv")
    shift = pd.read_csv(RESULTS / "method_comparison_v2" / "shift_comparison.csv")
    labels_selection = {
        "FAR-C simultaneous fixed registry": "FAR-C",
        "uncorrected threshold selection": "Uncorr.",
        "overall accuracy gate": "Accuracy",
        "empirical abstention without risk bound": "Empirical",
    }
    labels_shift = {
        "FAR-C independent deployment calibration": "FAR-C",
        "model-conditional posterior only": "Posterior",
        "split-conformal marginal coverage only": "Conformal",
    }
    selection = selection.set_index("method").loc[list(labels_selection)]
    shift = shift.set_index("method").loc[list(labels_shift)]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, TWO_PANEL_HEIGHT_IN), layout="constrained")
    for ax, data, labels, title in (
        (axes[0], selection, labels_selection, "(a) Policy selection"),
        (axes[1], shift, labels_shift, "(b) Population shift"),
    ):
        values = data["false_authorization_rate"].to_numpy()
        comparator_colors = [COLORS["slate"], COLORS["lavender"], COLORS["amber"]]
        colors = [COLORS["teal"]] + comparator_colors[:len(values) - 1]
        bars = ax.bar(range(len(values)), values, color=colors, width=0.68)
        rotation = 18 if ax is axes[0] else 0
        ax.set_xticks(
            range(len(values)),
            [labels[name] for name in data.index],
            fontsize=6.7,
            rotation=rotation,
            ha="right" if rotation else "center",
        )
        ax.set_ylabel("False-authorization rate")
        ax.set_ylim(0, max(values) * 1.22 + 0.01)
        ax.set_title(title, loc="left", pad=4)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.035 + 0.002, f"{value:.3f}", ha="center", fontsize=6.8)
    axes[1].set_ylabel("")
    polish_axes(*axes)
    save(fig, "false_authorization")


def power_and_planning() -> None:
    power = pd.read_csv(RESULTS / "theory_v3" / "certification_power.csv")
    plans = pd.read_csv(RESULTS / "theory_v3" / "predictive_planning_validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, TWO_PANEL_HEIGHT_IN), layout="constrained")
    styles = {
        0.05: (COLORS["green"], "Safe, p=0.05"),
        0.15: (COLORS["blue"], "Near boundary, p=0.15"),
        0.22: (COLORS["coral"], "Unsafe, p=0.22"),
    }
    for risk, (color, label) in styles.items():
        subset = power[np.isclose(power["true_risk"], risk)]
        axes[0].plot(subset["accepted_units"], subset["certification_power"], marker="o", ms=3, lw=1.2, color=color, label=label)
    axes[0].axhline(0.95, color=COLORS["axis"], ls="--", lw=1.0, label="0.95 reference")
    axes[0].set_xscale("log")
    axes[0].set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    axes[0].set_ylim(-0.03, 1.04)
    axes[0].set_ylabel("Certification probability")
    axes[0].set_xlabel("Independent accepted assets")
    axes[0].legend(frameon=False, ncol=1, fontsize=6.5)
    axes[0].set_title("(a) Exact power", loc="left", pad=4)

    labels = [f"{int(k)}/{int(n)}\np={p:.2f}" for k, n, p in zip(plans.initial_failures, plans.initial_accepted, plans.design_risk)]
    bars = axes[1].bar(range(len(plans)), plans["additional_units"], color=[COLORS["teal"], COLORS["amber"], COLORS["blue"]], width=0.62)
    axes[1].set_xticks(range(len(plans)), labels)
    axes[1].set_ylabel("Additional independent assets")
    axes[1].set_title("(b) Predictive plans", loc="left", pad=4)
    axes[1].set_ylim(0, max(plans["additional_units"]) * 1.18)
    for bar, units, probability in zip(bars, plans.additional_units, plans.exact_success_probability):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, units + 0.8,
            f"{int(units)} ({probability:.3f})", ha="center", va="bottom",
            fontsize=6.8, color=COLORS["text"],
        )
    polish_axes(*axes)
    save(fig, "power_planning")


def hairlab() -> None:
    policy = pd.read_csv(RESULTS / "hairlab_frontier_v2" / "policy_calibration_cells.csv")
    locked = pd.read_csv(RESULTS / "hairlab_frontier_v2" / "locked_evaluation_cells.csv")
    summary = pd.read_json(RESULTS / "hairlab_frontier_v2" / "summary.json", typ="series")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, TWO_PANEL_HEIGHT_IN), layout="constrained")
    for data, label, color in ((policy, "Policy calibration", COLORS["blue"]), (locked, "Locked evaluation", COLORS["teal"])):
        errors = np.sort(data["absolute_error"].to_numpy())
        axes[0].plot(np.arange(1, len(errors) + 1), errors, marker="o", ms=3, lw=1, color=color, label=f"{label} (n={len(errors)})")
    tolerance = float(policy["tolerance"].iloc[0])
    axes[0].axhline(tolerance, color=COLORS["coral"], ls="--", lw=1.1, label=f"Registered tolerance {tolerance:g}")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-5, 0.07)
    axes[0].set_ylabel("Absolute error (log scale)")
    axes[0].set_xlabel("Cell rank")
    axes[0].set_title("(a) Forecast errors", loc="left", pad=4)
    axes[0].legend(frameon=False, loc="upper left", fontsize=6.5)

    risk_values = [summary["policy_certificate"]["risk_upper"], summary["evaluation_summary"]["risk_upper"]]
    bars = axes[1].bar([0, 1], risk_values, color=[COLORS["blue"], COLORS["teal"]], width=0.58)
    axes[1].axhline(0.20, color=COLORS["coral"], ls="--", lw=1.1, label="Target risk 0.20")
    axes[1].set_xticks([0, 1], ["Policy\n20/20 retained", "Locked\n15/15 retained"])
    axes[1].set_ylabel("CP95 upper risk")
    axes[1].set_ylim(0, 0.235)
    axes[1].set_title("(b) Risk certificate", loc="left", pad=4)
    for bar, value in zip(bars, risk_values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.006, f"{value:.3f}", ha="center", fontsize=7.0)
    axes[1].legend(frameon=False, loc="upper left", fontsize=6.5)
    polish_axes(*axes)
    save(fig, "hairlab")


def rh20t() -> None:
    conditions = pd.read_csv(RESULTS / "rh20t_case_v1" / "condition_certificates.csv")
    planning = pd.read_csv(RESULTS / "rh20t_case_v1" / "width_and_evidence_planning.csv")
    fit_summary = pd.read_json(RESULTS / "rh20t_case_v1" / "fit_summary.json", typ="series")
    names = {
        "nominal": "Nominal",
        "downsample_10x": "Downsample",
        "additive_noise": "Noise",
        "linear_drift": "Drift",
        "missing_force_channel": "Missing force",
        "combined_degradation": "Combined",
    }
    conditions = conditions.set_index("condition").loc[list(names)]
    planning = planning.set_index("condition").loc[list(names)]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, TWO_PANEL_HEIGHT_IN), layout="constrained")
    colors = [COLORS["blue"], COLORS["slate"], COLORS["amber"], COLORS["ochre"], COLORS["coral"], COLORS["lavender"]]
    x = np.arange(len(conditions))
    axes[0].bar(x, conditions["mean_interval_half_width"], color=colors, width=0.68)
    threshold = float(fit_summary["overload_threshold_fit_target_q75"])
    axes[0].axhline(threshold, color=COLORS["blue_line"], ls="--", lw=1.1)
    axes[0].set_ylabel("Mean interval half-width")
    axes[0].set_title("(a) Interval width", loc="left", pad=4)
    axes[0].text(0.02, 0.94, f"Threshold {threshold:.3f}\nNominal 0/32", transform=axes[0].transAxes, va="top", fontsize=6.8, weight="bold")
    axes[0].set_xticks(x, [names[name] for name in conditions.index], rotation=25, ha="right", fontsize=6.3)

    reductions = 100 * planning["required_width_reduction_fraction_optimistic"].to_numpy()
    bars = axes[1].bar(x, reductions, color=colors, width=0.68)
    axes[1].set_ylabel("Width reduction (%)")
    axes[1].set_title("(b) Reduction target", loc="left", pad=4)
    axes[1].set_xticks(x, [names[name] for name in conditions.index], rotation=25, ha="right", fontsize=6.3)
    for bar, value in zip(bars, reductions):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.0f}%", ha="center", fontsize=6.4)
    polish_axes(*axes)
    save(fig, "rh20t")


def verified_extensions() -> None:
    subprocess.run([sys.executable, str(AUDIT_FIGURE_GENERATOR), "--results-dir", str(RESULTS), "--output-dir", str(OUTPUT)], check=True)


def main() -> None:
    global RESULTS, OUTPUT
    parser = argparse.ArgumentParser(description="Regenerate figures from frozen results.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()
    RESULTS = args.results_dir.resolve()
    OUTPUT = args.output_dir.resolve()
    configure()
    generators = {
        "workflow": workflow,
        "information_frontier": information_frontier,
        "power_planning": power_and_planning,
        "false_authorization": false_authorization,
        "hairlab": hairlab,
        "verified_extensions": verified_extensions,
        "rh20t": rh20t,
    }
    if tuple(generators) != FIGURE_KEYS:
        raise RuntimeError("figure generators do not follow the canonical registry order")
    for key in FIGURE_KEYS:
        generators[key]()


if __name__ == "__main__":
    main()
