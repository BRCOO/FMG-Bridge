# MIMIC-IV Experiment Protocol

## Preprocessing

```powershell
python prepare_dataset.py --dataset mimic-iv --raw-dir data/raw/mimic-iv --out-dir data/processed --mimic-cohort-limit 10 --mimic-resample-minutes 60 --mimic-min-hours 12
```

## Mining

```powershell
python scripts/run_mimic_experiment.py --input data/processed/mimic-iv --limit 5
```

## Current Defaults

- cohort source: `icu/icustays.csv.gz`
- minimum ICU stay: `12` hours
- feature set: `core`
- resampling interval: `60` minutes
- eventizer: `ICUEventizer`
- eventizer window: `6` buckets
- change threshold: `0.25`
- segmenter window: `6` buckets
- support filter: disabled for the current ICU runner defaults

## Current Output Contract

- one `*.npy` per ICU stay
- one `*.json` metadata file per ICU stay
- one `mimic_iv_index.json` listing emitted stays
- one `mimic_iv_stay_<stay_id>_result.json` per mined stay under `artifacts/results/mimic_iv/`
- one `mimic_iv_summary.json` aggregating processed stays, timings, motif/rule counts, and metadata snapshots

## ICU Eventization Notes

- Numeric channels keep the existing quantile-level and change events from the base miner.
- ICU-specific augmentation adds explicit missingness events for core vitals/labs.
- Binary intervention channels add onset/offset events for `ventilation_on`, `vasopressor_on`, and `sedation_on`.
- Selected physiologic channels add asymmetric `deterioration` and `recovery` events using feature-specific direction defaults.

## Remaining Work

- improve lab-to-stay mapping performance for larger cohorts
- benchmark on `cohort_limit = 100+` and compare runtime by table
- tune ICU miner presets against longer stays and denser feature sets
