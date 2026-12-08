from farc_r5.method_comparison import run_selection_comparison, run_shift_comparison


def test_simultaneous_method_reduces_false_authorization() -> None:
    summary, _ = run_selection_comparison(repetitions=500, seed=7)
    rates = summary.set_index("method").false_authorization_rate
    assert rates["FAR-C simultaneous fixed registry"] <= 0.05
    assert rates["uncorrected threshold selection"] > rates["FAR-C simultaneous fixed registry"]
    assert rates["empirical abstention without risk bound"] > rates["FAR-C simultaneous fixed registry"]


def test_deployment_calibration_stops_shifted_unsafe_policy() -> None:
    summary = run_shift_comparison(repetitions=500, seed=9)
    rates = summary.set_index("method").false_authorization_rate
    assert rates["FAR-C independent deployment calibration"] <= 0.05
    assert 0.05 < rates["model-conditional posterior only"] < 0.30
    assert rates["split-conformal marginal coverage only"] > 0.5
