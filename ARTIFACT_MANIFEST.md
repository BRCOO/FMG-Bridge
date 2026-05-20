# Artifact Manifest

Repository: https://github.com/BRCOO/FMG-Bridge

## Core Protocol Files

- `docs/experiments/icde_comparator_split_manifest.json`: locked split manifest.
- `docs/experiments/icde_mining_contract.json`: mining and selection contract.
- `docs/experiments/icde_transfer_harmonization_manifest.json`: external transfer schema mapping.
- `docs/experiments/icde_comparator_execution_manifest.json`: comparator execution contract.
- `docs/experiments/ICDE_BASELINE_EXECUTION_PROTOCOL.md`: baseline execution protocol.
- `docs/experiments/ICDE_READINESS_PROTOCOL.md`: readiness and validation protocol.

## Main Reproduction Scripts

- `scripts/run_contract_quality_complete.py`: closed contract-quality table.
- `scripts/run_comparator_bridge_eval.py`: frozen bridge evaluation.
- `scripts/run_comparator_external_transfer.py`: locked transfer audit.
- `scripts/run_comparator_stress_matrix.py`: supervised stress matrix.
- `scripts/run_comparator_efficiency.py`: protocol-cost audit.
- `scripts/run_fmgbridge_budget_scalability.py`: candidate-growth probe.
- `scripts/run_event_store_profiler.py`: event-store/anchor-index profiler.
- `scripts/run_schema_budget_sensitivity.py`: schema-budget sensitivity.
- `scripts/run_fmgbridge_topk_scaling.py`: top-K selection scaling.
- `scripts/merge_icde_baseline_evidence.py`: evidence bundle merge.

## Figure Source Data

- `paper/figures/source_data/*.csv`: source tables for the paper figures.
- `paper/figures/*.pdf`: camera-ready figure outputs used by the manuscript.

## Data Policy

No patient-level data, credentialed source data, or derived per-episode event tables are included in this repository. Users must configure local dataset paths in `configs/data_paths.local.json` after obtaining the relevant data-use permissions.

## Fixed Release Recommendation

For review and archival use, create a GitHub release tag such as `icde-2027-submission-v1` and archive it on Zenodo to obtain a DOI. The paper should cite the release tag or DOI rather than an unpinned branch.
