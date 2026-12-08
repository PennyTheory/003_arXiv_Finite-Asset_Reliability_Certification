import numpy as np
import pandas as pd

from farc_r5.hairlab_frontier import _feature_groups, fit_ridge, predict_ridge


def test_ridge_state_uses_fit_imputation_and_finite_leverage() -> None:
    frame = pd.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(8)],
            "capacity_cycle_1": np.linspace(1.0, 0.9, 8),
            "capacity_ratio_prefix_slope": np.linspace(-0.001, -0.004, 8),
            "voltage_mean_prefix_mean": [3.5, 3.4, np.nan, 3.3, 3.2, 3.1, 3.0, 2.9],
        }
    )
    targets = pd.Series(
        np.linspace(0.95, 0.80, 8), index=frame.cell_id, name="target"
    )
    baseline, full = _feature_groups(frame)
    assert len(full) > len(baseline)
    state = fit_ridge(frame, targets, full)
    prediction, leverage = predict_ridge(state, frame)
    assert np.isfinite(prediction).all()
    assert np.isfinite(leverage).all()
    assert (leverage >= 1.0).all()
