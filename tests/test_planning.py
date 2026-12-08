import math

import pytest

from farc_r5.planning import (
    BinomialCertificate,
    certificate_deficit,
    clopper_pearson_upper,
    maximum_allowable_failures,
    minimum_additional_zero_error_units,
)


def test_zero_failure_boundary_at_primary_gate():
    assert clopper_pearson_upper(0, 28) > 0.10
    assert clopper_pearson_upper(0, 29) <= 0.10


@pytest.mark.parametrize(
    "failures,accepted,additional",
    [(3, 38, 38), (2, 7, 54), (6, 59, 57), (11, 49, 130)],
)
def test_frozen_branch_additional_unit_plans(failures, accepted, additional):
    assert minimum_additional_zero_error_units(failures, accepted) == additional


def test_maximum_allowable_failures_reports_sample_size_impossibility():
    assert maximum_allowable_failures(7) is None
    assert maximum_allowable_failures(38) == 0
    assert maximum_allowable_failures(59) == 1


def test_certificate_payload_separates_deficit_and_plans():
    payload = BinomialCertificate(3, 38).as_dict()
    assert payload["certified"] is False
    assert payload["certificate_deficit"] == pytest.approx(0.0915881113)
    assert payload["failure_reduction_required_at_current_n"] == 3
    assert payload["additional_zero_error_units_required"] == 38


def test_invalid_counts_fail_closed():
    with pytest.raises(ValueError):
        certificate_deficit(2, 1)
