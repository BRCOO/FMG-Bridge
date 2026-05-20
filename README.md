# FMG-Bridge Artifact

This repository contains the implementation and artifact manifest for **FMG-Bridge: Contracted Temporal Program Discovery under Schema Shift**.

The artifact is organized around a fixed evaluation contract: shared schema projection, frozen bridge compilation, locked train/validation/test splits, transfer harmonization, stress probes, seed panels, and evidence manifests. The repository does not redistribute MIMIC-IV, eICU, or HiRID data; users must obtain those datasets from their official sources and configure local paths.

## Contents

- `src/icu/comparators/`: discovery baselines, frozen bridge utilities, metrics, mining contract, transfer, stress, efficiency, and statistical helpers.
- `scripts/`: reproducibility entry points used for the ICDE evidence tables and figures.
- `docs/experiments/`: protocol notes, split manifests, mining contracts, and transfer harmonization manifests.
- `paper/figures/`: publication figure outputs and source CSV files used to regenerate figures.
- `artifacts/evidence/`: compact, shareable evidence summaries and run manifests. Patient-level derived files are intentionally not included.
- `configs/`: data path template and local environment template.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/test_comparator_metrics.py tests/test_comparator_bridge.py tests/test_comparator_mining_contract.py
```

For full experiments, copy `configs/data_paths.example.json` to `configs/data_paths.local.json`, fill in local dataset paths, and run the protocol scripts listed in `ARTIFACT_MANIFEST.md`.

## Data Access

This artifact uses three regulated or externally hosted ICU resources. They are not redistributed here.

- **MIMIC-IV**: obtain access through PhysioNet credentialing and data-use agreements.
- **eICU Collaborative Research Database**: obtain access through PhysioNet credentialing and data-use agreements.
- **HiRID**: obtain access through the official HiRID/PhysioNet release and required agreements.

The scripts expect locally prepared event tables or raw dataset roots specified in `configs/data_paths.local.json`. The paper's public artifact includes only manifests, source code, aggregate metrics, and figure source data.

## Reproducibility Scope

The released artifact supports:

- contract-quality table regeneration from completed manifest rows,
- frozen bridge metric recomputation on configured local data,
- schema-budget and transfer-harmonization checks,
- top-K and 989-episode candidate-growth evidence checks,
- 5,000-episode event-store profiler summary checks,
- figure regeneration from released source CSV files.

The paper does not claim deployment-scale full-cohort mining throughput; the completed contract benchmark separates 989-episode candidate mining from 5,000-episode event-store profiling.

## Citation

If you use this artifact, cite the ICDE submission and this repository release.
