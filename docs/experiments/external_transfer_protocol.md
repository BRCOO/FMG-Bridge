# External Transfer Validation Protocol

## Purpose
- Validate locked algorithm profile transferability on independent cohorts without retuning.
- Emit a single quality-check report with per-cohort pass/fail and delta-vs-baseline metrics.

## Inputs
- Cohort config JSON (default): `docs/experiments/external_transfer_cohorts.sample.json`
- Baseline metrics (default): `artifacts/results/mimic_iv/eval_protocol_20260402_221149/eval_protocol_20260402_221149_key_metrics.json`

## Cohort Config Format
```json
{
  "cohorts": [
    {
      "name": "external_site_a",
      "input": "data/processed/external-site-a/mimic-iv-compatible",
      "limit": 20
    }
  ]
}
```

Fields:
- `name`: unique cohort label used for output folder naming
- `input`: path to cohort episode directory
- `limit`: optional run limit (defaults to script `DefaultLimit`)

## Command
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/run_external_transfer_validation.ps1"
```

Optional strict mode (non-zero exit on transfer fail):
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/run_external_transfer_validation.ps1" -FailOnTransferFail
```

ICDE multi-cohort mode (recommended):
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/run_external_transfer_validation.ps1" `
  -CohortConfig "docs/experiments/external_transfer_cohorts.hirid.mid60.json" `
  -MinExecutedExternalCohorts 2 `
  -FailOnTransferFail
```

## Outputs
- `artifacts/results/mimic_iv/external_transfer_<timestamp>/...`
- `artifacts/results/mimic_iv/external_transfer_<timestamp>/external_transfer_<timestamp>_metrics.json`
- `artifacts/results/mimic_iv/QUALITY_CHECK_<timestamp>_external_transfer.md`

## Transfer Decision Rules (strict ICDE default)
- `executed_external_cohorts >= 2` (hard gate, default via `-MinExecutedExternalCohorts 2`)
- `overall_pass == true` per executed external cohort
- `delta_top5_unique_groups >= -1`
- `delta_top10_unique_groups >= -2`
- `delta_top5_score_min >= -0.4`

## Boundary Notes
- This protocol reports algorithm transferability only.
- Missing cohort paths are always marked `skipped_missing_input`; they are never counted as pass.
