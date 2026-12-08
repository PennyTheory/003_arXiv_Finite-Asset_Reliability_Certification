"""Model-agnostic sensor-state reason codes for refusal decisions."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorStateInputs:
    required_channel_present: bool
    noise_within_limit: bool = True
    drift_within_limit: bool = True
    sampling_within_limit: bool = True
    observability_passed: bool | None = None


def diagnose_sensor_state(inputs: SensorStateInputs) -> dict[str, object]:
    """Return auditable, noncausal sensor-state flags and a refusal reason."""
    missing = not inputs.required_channel_present
    corruption = inputs.required_channel_present and not all(
        (
            inputs.noise_within_limit,
            inputs.drift_within_limit,
            inputs.sampling_within_limit,
        )
    )
    structural = (
        inputs.required_channel_present
        and not corruption
        and inputs.observability_passed is False
    )
    if missing:
        primary = "missing_channel"
    elif corruption:
        primary = "acquisition_corruption"
    elif structural:
        primary = "structural_observability_loss"
    else:
        primary = "sensor_state_ok"
    return {
        "primary_sensor_state": primary,
        "refusal_required": primary != "sensor_state_ok",
        "flags": {
            "missing_channel": missing,
            "noise_limit_exceeded": not inputs.noise_within_limit,
            "drift_limit_exceeded": not inputs.drift_within_limit,
            "sampling_limit_exceeded": not inputs.sampling_within_limit,
            "structural_observability_loss": structural,
        },
        "interpretation": (
            "diagnostic reason code; not an inferred physical degradation state"
        ),
    }

