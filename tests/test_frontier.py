import pandas as pd

from farc_r5.frontier import binomial_certifiability_frontier, paired_monotonicity_audit


def test_frontier_marks_first_zero_failure_certificate():
    frontier = binomial_certifiability_frontier(30)
    assert not frontier.loc[frontier.accepted_units.eq(28), "zero_failure_certifiable"].item()
    assert frontier.loc[frontier.accepted_units.eq(29), "zero_failure_certifiable"].item()


def test_paired_monotonicity_detects_a_degradation_violation():
    rows = []
    cell_id = 0
    for horizon in (32, 128):
        for sampling in (16, 64):
            for noise in (0.05, 0.20):
                for replications in (1, 4):
                    for dropout in (0.0, 0.5):
                        for shift in ("matched", "scale"):
                            value = float(horizon == 128)
                            if horizon == 128 and sampling == 64 and noise == 0.05 and replications == 4 and dropout == 0.0 and shift == "matched":
                                value = -1.0
                            rows.append({
                                "cell_id": cell_id,
                                "horizon": horizon,
                                "sampling_points": sampling,
                                "noise_sd": noise,
                                "replications": replications,
                                "dropout": dropout,
                                "shift": shift,
                                "retention": value,
                            })
                            cell_id += 1
    audit = paired_monotonicity_audit(pd.DataFrame(rows))
    assert audit.violations.sum() > 0
