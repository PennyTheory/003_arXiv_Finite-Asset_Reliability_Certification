# Finite-Asset Reliability Certification

Code and frozen results for “Finite-Asset Reliability Certification: Action-Risk Guarantees, Observability Bounds, and Evidence Planning.” The repository regenerates the controlled studies and seven manuscript figures. The number checker runs 21 selected assertions, including two UConn diagnostics, plus the RH20T grouped-coverage and Table 8 aggregate contracts.

## Install and verify

Use Python 3.11 or newer. Run from the repository root. Use an absent or empty directory for `reproduce.py --output`. Choose a fresh directory for repeat runs.

```bash
python -m pip install -e '.[test]'
export PYTHONPATH=src
python -m pytest -q tests
python scripts/verify/reproduce.py --output outputs/reproduced
python scripts/verify/verify.py --results outputs/reproduced
python scripts/verify/recompute_existing.py
python scripts/verify/check_paper_numbers.py
python scripts/verify/recompute_locked_evaluation.py
python scripts/figures/generate_submission_figures.py --output-dir outputs/figures
```

The controlled pair regenerates and checks the factorial, cost, observability, theory, method-comparison, pseudo-replication, and Holm studies. It also runs a synthetic three-domain gate fixture as a program test. The Table 8 check uses the shipped production and independent aggregates. Provider inputs are required for the full model evaluation.

Run the pseudo-replication and Holm checks separately with these commands. The Holm verifier invokes the generator when its `--generated` directory is absent.

```bash
python scripts/controlled/run_extensions.py --output outputs/controlled_extensions
python scripts/verify/recompute_v1_1.py --results outputs/controlled_extensions --output outputs/independent_v1_1
python scripts/controlled/run_holm_v2.py --output outputs/holm_v2
python scripts/verify/recompute_holm_v2.py --generated outputs/holm_v2 --output outputs/independent_holm_v2
python scripts/verify/check_paper_numbers.py --seed-sensitivity-only
```

## Manuscript reproduction map

Commands below assume `PYTHONPATH=src`. The last column applies to the listed command. Figures use the shipped evidence, and the full data runs are documented in the next section.

| Manuscript item | Command | Needs raw data? |
|---|---|---|
| Table 1 — Reliability-layer definitions | No computation | No |
| Table 2 — Controlled executable certification | `python scripts/controlled/run_controlled_factorial.py --output outputs/factorial` | No |
| Table 3 — Two-world observability | `python scripts/controlled/run_controlled_observability.py --output outputs/observability` | No |
| Table 4 — Predictive follow-up plans | `python scripts/controlled/run_theory_experiment.py --output outputs/theory` | No |
| Table 5 — Controlled selection and shift | `python scripts/controlled/run_method_comparison.py --output outputs/method_comparison` | No |
| Table 6 — HAIRLAB, shipped error and risk check | `python scripts/verify/recompute_existing.py` | No |
| Table 6 — HAIRLAB, full evaluation | `python scripts/controlled/run_hairlab_frontier.py --cycles "$HAIRLAB_CYCLES" --roles configs/hairlab_roles.csv --output outputs/hairlab` | Yes |
| Table 7 — UConn, shipped exact-risk check | `python scripts/verify/recompute_locked_evaluation.py` | No |
| Table 7 — UConn, full evaluation | Run the four UConn commands below | Yes |
| Table 8 — Three-domain aggregate contract | `python scripts/verify/check_paper_numbers.py --seed-sensitivity-only` | No |
| Table 8 — Three-domain production and independent evaluation | Run the Paderborn, integrated model, and seed-sensitivity commands below | Yes |
| Figure 1 — Workflow | `python scripts/figures/generate_submission_figures.py --output-dir outputs/figures` | No |
| Figure 2 — Executable retention | `python scripts/figures/generate_submission_figures.py --output-dir outputs/figures` | No |
| Figure 3 — Power and follow-up planning | `python scripts/figures/generate_submission_figures.py --output-dir outputs/figures` | No |
| Figure 4 — False authorization | `python scripts/figures/generate_submission_figures.py --output-dir outputs/figures` | No |
| Figure 5 — HAIRLAB errors and risk bounds | `python scripts/figures/generate_submission_figures.py --output-dir outputs/figures` | No |
| Figure 6 — Statistical-unit, Holm, and UConn audits | `python scripts/figures/generate_audit_extension_figure.py --output-dir outputs/figures` | No |
| Figure 7 — RH20T width and planning | `python scripts/figures/generate_submission_figures.py --output-dir outputs/figures` | No |
| Pseudo-replication | `python scripts/controlled/run_extensions.py --output outputs/controlled_extensions` then `python scripts/verify/recompute_v1_1.py --results outputs/controlled_extensions` | No |
| Holm multiplicity | `python scripts/verify/recompute_holm_v2.py --generated outputs/holm_v2` | No |
| RH20T nominal grouped coverage | `python scripts/verify/check_paper_numbers.py` | No |
| RH20T acquisition-quality case, full evaluation | `python scripts/controlled/run_rh20t_retained_case.py --cache "$RH20T_CACHE" --roles configs/rh20t_roles.csv --roles-manifest configs/rh20t_roles_manifest.json --output outputs/rh20t` | Yes |

## Real-data inputs

Obtain inputs under the providers’ terms. The role registries contain public unit identifiers and role assignments with assignment metadata, including RH20T episode and block counts. They contain no measurements. Shipped HAIRLAB and UConn cell tables contain identifiers, roles, derived errors, tolerances, and evaluation flags. The RH20T coverage file contains aggregate counts. All full-data commands below use local inputs, with paths supplied through the named shell variables.

### HAIRLAB

Use Mendeley Data version 2, DOI `10.17632/nsc7hnsg4s.2`. Set `HAIRLAB_CYCLES` to the prepared cycle CSV `04_cycle_targets_features.csv`. The runner checks the frozen SHA-256 `18282000be8959d154a7fe5d3cd40acd64ce50084398013df1c33676bde985ff`. It reads `cohort` (`hairlab`), `cell_id`, `cycle_index` (cycle number), `capacity_ratio` (dimensionless normalized capacity), `voltage_mean` and `voltage_std` (V), `current_mean` and `current_std` (A), `temperature_mean` and `temperature_std` (°C), `internal_resistance_mean` and `internal_resistance_std` (Ω), `duration` (s), and `waveform_count` (sample count). Preserve the original feature scale and missing-value encoding for the registered digest. Cycles 1–50 provide features. Cycle 100 provides the target.

The Table 6 command uses the shipped roles. To regenerate the registry, pass the prepared cell census CSV as `--census "$HAIRLAB_CENSUS"` to `scripts/real_data/hairlab/freeze_hairlab_roles.py` with `--output-directory outputs/hairlab_roles`. The reader uses `cohort`, `cell_id`, and `eligible_100_cycle` (literal `True` for eligible cells). The census digest is recorded in `configs/hairlab_roles_manifest.json`.

### UConn–ISU–ILCC

Use DOI `10.1016/j.jpowsour.2024.235813`. Set `UCONN_SOURCE` to a directory containing `rpt_data.zip` and `rapid-soh-estimation-from-short-pulses-main.zip`. Processing hashes the official code archive for provenance. RPT members must match `rpt_data/rpt_cell_NN_partK.csv`, with two-digit cell IDs. Required columns are `RPT Number`, `Step Number`, `State`, `Time (s)`, `Voltage (V)`, `Current (A)`, `Capacity (Ah)`, `Segment Key`, `Pulse Type`, `Pulse SOC` (percent), and `Life`. The processor selects `Life=1st` and RPTs 0, 1, 2, and 10. It uses `ref_dchg` for reference capacity and three-step `slowpulse` segments at SOC 20, 50, and 90 with `Pulse Type` values `chg` and `dchg` for DCIR. The optional source signal audit also expects `README.txt`, `LICENSE.txt`, `CyclingParameters.csv`, `cycling_part1.zip`, and `cycling_part2.zip` with the hashes in its source. It checks the full RPT header, including the leading row index, `Week Number`, `Date (yyyy.mm.dd hh.mm.ss)`, and `Num Cycles`.

The model stage reads `fit.csv` and `development.csv` with `cell_id`, 24 features, and `outcome_q_rpt10` (Ah), plus `policy_calibration_inputs.csv` and `locked_evaluation_inputs.csv` with IDs and the same features. The six anchor columns are `anchor_q_rpt0` through `anchor_q_rpt2`, `anchor_delta_q_0_1`, `anchor_delta_q_1_2` (Ah), and `anchor_q_slope_0_2` (Ah per RPT index). The 18 `enhanced_dcir_rpt{0,1,2}_{chg,dchg}_{20,50,90}` features are in Ω. Role predictions contain `cell_id`, `anchor_capacity__prediction_q_rpt10` and `enhanced_capacity_dcir__prediction_q_rpt10` (Ah). The matching files under `sealed/` contain `cell_id` and `outcome_q_rpt10`. The locked runner reads the calibration summary and requires the positive certificate gate before it reads locked outcomes.

```bash
python scripts/real_data/uconn/run_processing.py --source "$UCONN_SOURCE" --roles configs/uconn_roles.json --output outputs/uconn/processing
python scripts/real_data/uconn/run_model_development.py --processed outputs/uconn/processing --output outputs/uconn/model
python scripts/real_data/uconn/run_policy_calibration.py \
  --predictions outputs/uconn/model/policy_calibration_predictions.csv \
  --outcomes outputs/uconn/processing/sealed/policy_calibration_outcomes.csv --output outputs/uconn/calibration
python scripts/real_data/uconn/run_locked_evaluation.py \
  --predictions outputs/uconn/model/locked_evaluation_predictions.csv \
  --outcomes outputs/uconn/processing/sealed/locked_evaluation_outcomes.csv \
  --calibration-summary outputs/uconn/calibration/calibration_summary.json --output outputs/uconn/locked
python scripts/verify/recompute_locked_evaluation.py --calibration outputs/uconn/calibration --locked outputs/uconn/locked
```

### RH20T

Use the RH20T cfg1 archive described by DOI `10.1109/ICRA57147.2024.10611615`, SHA-256 `4a3c8e1c1b341563606305c524466c360ae94db434e30c5284a669be39803f99`. Set `RH20T_CACHE` to the prepared numeric cache directory for the command in the reproduction map. Its `audit_report.json` must record `archive_sha256`, `status` (`complete`), `compressed_bytes_read`, and `archive_size_bytes` with matching byte counts. The `independent_verification.json` requires `verification_status` (`passed`) and `cache_key_sha256` equal to the archive digest. The runner checks `episodes.csv` against `source_episodes_csv_sha256` in the shipped roles manifest. Consumed columns are `episode_key`, `task_id`, `task_user_block_id`, `numeric_valid` (literal `True` for valid episodes), and `numeric_file` (relative NPZ path).

Each referenced NPZ supplies numeric `hf_timestamp_ms`, `joint_timestamp_ms`, and `gripper_timestamp_ms` streams in milliseconds. It also supplies row-aligned `hf_ft_zeroed` (six force/torque channels, first three are force), `hf_tcp` (tool-center-point pose), and `joint_value` (first seven are joint positions). Values retain the cache’s force, torque, pose, and joint units. The runner applies no physical unit conversion. The target is future resultant force in the input force units.

### Paderborn

Use the benchmark described by DOI `10.36001/phme.2016.v3i1.1577`. Set `PADERBORN_PACKAGE` to a prepared HDF5 package. The processor reads `metadata/recording_index.csv` with `bearing_id`, `condition`, `hdf5_shard` (relative filename), and `hdf5_group` (group path). It reads `metadata/bearing_ontology.csv` with `bearing_id` and `cohort` (`healthy` maps to 0, other cohorts to 1). It hashes `metadata/package_manifest.csv` as a whole file. The runner reads no columns from that manifest. Each shard group has a `signals` subgroup with numeric `phase_current_1`, `phase_current_2`, and `vibration_1` arrays. Features retain the package’s phase-current and vibration units. Skew and kurtosis are dimensionless.

The output contains 32 bearings with 72 feature columns named `{condition}__{channel}__{stat}` across four conditions. The statistics are `mean`, `std`, `rms`, `ptp`, `skew`, and `kurtosis`. Pass this directory to `--paderborn-processing`. The integrated reader uses `development.csv` with `bearing_id`, features and `outcome_damaged` (0/1), `policy_calibration_inputs.csv` with IDs and features, and `sealed/policy_calibration_outcomes.csv` with IDs and outcomes.

```bash
python scripts/real_data/paderborn/run_processing.py --package "$PADERBORN_PACKAGE" \
  --roles configs/paderborn_roles.json --output outputs/paderborn/processing
```

### MIT battery and CNC14 milling

Use MIT battery data DOI `10.1038/s41560-019-0356-8`. Set `BATTERY_PACKAGE` to a prepared package with `data/04_cycle_targets_features.csv`. This CSV requires `cohort`, `cell_id`, `cycle_index`, `capacity_ratio` (dimensionless), `valid_capacity` (Boolean), and `voltage_mean`, `voltage_std` (V), `current_mean`, `current_std` (A), `temperature_mean`, `temperature_std` (°C), `internal_resistance_mean`, and `internal_resistance_std` (Ω). For `mit_severson`, cycles 1–10 supply features and cycle 500 supplies the measured capacity-ratio outcome. The same table contains the 77 `hairlab` cell IDs and early-cycle rows used for the auxiliary acquisition-schema check, with temperature and internal resistance unavailable.

Use CNC14 DOI `10.5281/zenodo.21608174`. Set `CNC14_FILE` to `FeatureAndMetadata_Milling.csv`. The separator is a semicolon and the header is the second line. Required columns are `TollIndex` (integer tool ID), `FileName` (record ID), and `CycleToFailureNormalized` (dimensionless normalized remaining life, decimal comma accepted). The first 120 columns must include numeric `Current*` and `Accelerometer*` features on their published scales. The runner checks for 14 distinct physical tools.

### Integrated model and Table 8

Use the prepared MIT/HAIRLAB and CNC14 inputs and the Paderborn processing output above. The model reads the generated `battery_features.csv`, `bearing_features.csv`, and `milling_features.csv` and their processing manifest. Run the model and the independent check using the same parameter registry. The seed-sensitivity runner reruns the four registered replicates and emits full local evidence. `recompute_seed_sensitivity.py` requires provider data and full production outputs, including the original production program and the full local seed result.

```bash
python scripts/extension/processing/build_features.py --battery-package "$BATTERY_PACKAGE" \
  --paderborn-processing outputs/paderborn/processing --milling-file "$CNC14_FILE" \
  --output-dir outputs/integrated/processing
python scripts/extension/model/develop_models.py --input-dir outputs/integrated/processing \
  --output-dir outputs/integrated/model
python scripts/extension/independent/recompute_results.py --draws outputs/integrated/model/posterior_draws.csv \
  --policy-rows outputs/integrated/model/policy_rows.csv --config outputs/integrated/model/FROZEN_MODEL_CONFIG.json \
  --output outputs/integrated/INDEPENDENT_MODEL_RESULT.json
python scripts/extension/evidence/run_seed_sensitivity.py --input-dir outputs/integrated/processing \
  --output outputs/integrated/SEED_SENSITIVITY.json
python scripts/extension/evidence/recompute_seed_sensitivity.py \
  --production-result outputs/integrated/SEED_SENSITIVITY.json \
  --production-program scripts/extension/evidence/run_seed_sensitivity.py \
  --output outputs/integrated/INDEPENDENT_SEED_SENSITIVITY.json
```

The integrated feature builder and formal runner also accept these auxiliary inputs.

- `--nasa-mill` points to a MATLAB file containing a `mill` struct array with `case`, `run`, `VB` (flank wear in mm), and synchronized `vib_table`, `vib_spindle`, `AE_table`, and `AE_spindle` waveforms on their source scales.
- `--xjtu-package` points to `minute_features.csv` with `record_key`, `bearing_id`, `record_index` (minute-record index), and `horizontal_{feature}` and `vertical_{feature}` columns on their prepared scales. `feature_contract.json` supplies `independent_unit` (`bearing_id`), `axes` (`["horizontal", "vertical"]`), `axis_features`, and `record_count`. `package_manifest.json` supplies the table digest under `output_sha256["minute_features.csv"]`.
- `--phm2010-root` contains `cN/cN_wear.csv` for cutters 1, 4, and 6, with exactly `cut` and `flute_1` through `flute_3` (µm) for cuts 1–315. Each `cN/cN/c_N_KKK.csv` is a headerless, synchronized seven-channel record with three-digit cut index `KKK`. Columns 4–6 are vibration and column 7 is acoustic emission, in the provider’s recorded units.
