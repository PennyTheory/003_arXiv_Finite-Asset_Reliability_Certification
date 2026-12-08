from farc_r5.diagnosis import DiagnosticInputs, diagnose


def test_sample_size_failure_has_priority_when_zero_errors_cannot_pass():
    result = diagnose(DiagnosticInputs(accepted_units=7, failures=2))
    assert result["primary_diagnosis"] == "sample_size_failure"
    assert result["failure_flags"]["sample_size_failure"] is True
    assert result["failure_flags"]["excess_error_evidence"] is False


def test_excess_error_evidence_when_sample_count_could_certify():
    result = diagnose(DiagnosticInputs(accepted_units=59, failures=6))
    assert result["primary_diagnosis"] == "excess_error_evidence"
    assert result["maximum_allowable_failures_at_current_n"] == 1


def test_multiple_failure_certificates_are_retained():
    result = diagnose(
        DiagnosticInputs(
            accepted_units=59,
            failures=6,
            observability_passed=False,
            policy_cost=7.04,
            comparator_cost=6.60,
        )
    )
    assert result["active_failure_certificates"] == [
        "observability_failure",
        "excess_error_evidence",
        "cost_failure",
    ]


def test_certified_branch_has_no_failure_certificate():
    result = diagnose(DiagnosticInputs(accepted_units=40, failures=0))
    assert result["primary_diagnosis"] == "certified"
    assert result["active_failure_certificates"] == []
