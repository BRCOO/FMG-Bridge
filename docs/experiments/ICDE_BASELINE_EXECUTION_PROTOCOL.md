# ICDE Baseline Execution Protocol

> Frozen contracts and baseline family bindings for the ICDE comparator evidence pack.
> Created: `2026-05-02`

## Manifest Index

| Manifest | Path | Role |
|----------|------|------|
| Execution manifest | `icde_comparator_execution_manifest.json` | Shared bridge protocol, seed panel, stress profile |
| Split manifest | `icde_comparator_split_manifest.json` | Patient-grouped `subject_id` frozen episode split |
| Transfer harmonization manifest | `icde_transfer_harmonization_manifest.json` | Cross-cohort feature intersection and unit normalization |
| Mining contract | `icde_mining_contract.json` | Shared time binning, support/confidence/motif thresholds |

## Mandatory Supervised Baselines

These seven predictive baselines are required for the fully supervised result layer:

1. **LR-Stats** — logistic regression on handcrafted episode summaries
2. **GBDT-Stats** — histogram gradient boosting on handcrafted episode summaries
3. **RETAIN** — reverse-time visit attention (NeurIPS 2016)
4. **GRU-D** — missingness-aware GRU (2016 preprint)
5. **mTAN** — multi-time attention network (ICLR 2021)
6. **AdaCare** — channel reweighting with causal aggregation (AAAI 2020)
7. **STraTS-supervised variant** — sparse irregular transformer, supervised-only training (TKDD 2022)

## Mandatory Mining Baselines

These three discovery baselines are required for the discovery-only and discovery-bridge result layers:

1. **PrefixSpan** — sequential pattern mining (ICDE 2001)
2. **RuleGrowth** — sequential rule mining
3. **Matrix Profile** — motif-discovery primitive (ICDM 2016)

## Shared Contracts

- **Execution manifest** (`icde_comparator_execution_manifest.json`) — controls `top_k`, bridge encoding, logistic probe grid, bridge selection metric/rule, calibration, time discretization, gap rule, candidate budget cap, seed panel, stress profile, and references to split/transfer manifests
- **Split manifest** (`icde_comparator_split_manifest.json`) — frozen `patient_split_v1` with `subject_id`-grouped, `episode_id`-listed train/val/test membership; loaded by all supervised and discovery runners
- **Transfer harmonization manifest** (`icde_transfer_harmonization_manifest.json`) — shared feature order, unit normalization, and report fields for external cohort evaluation
- **Mining contract** (`icde_mining_contract.json`) — shared `time_discretization`, `top_k`, `candidate_budget_cap`, `support_grid`, `confidence_grid`, and `motif_distance_quantile` for all mining baselines

## Result Layers

All reported results must be labeled as one of:

1. **Discovery-only** — raw mining output; no supervised bridge
2. **Discovery + frozen bridge** — discovery methods mapped to risk scores through one shared logistic probe
3. **Fully supervised** — end-to-end trained predictive baselines

These three layers must never be mixed into a single unqualified ranking.

## STraTS Execution Boundary

- Input representation: sparse event tokens with relative-hour time embeddings
- Observation process: explicit mask channel retained
- Training mode: supervised-only, no self-supervised pretraining
- Naming rule: report as `STraTS-supervised variant` unless pretraining is later implemented
- Current implementation: transformer-based sequence classifier with time embeddings, matching the STraTS supervised-only configuration

## Execution Order

1. Freeze split manifest (`freeze_icde_comparator_split_manifest.py`)
2. Run supervised comparator pack (`run_comparator_pack.py`)
3. Run discovery pack (`run_comparator_discovery_pack.py`)
4. Run bridge eval (`run_comparator_bridge_eval.py`)
5. Run external transfer (`run_comparator_external_transfer.py`)
6. Run stress matrix (`run_comparator_stress_matrix.py`)
7. Merge all evidence (`merge_icde_baseline_evidence.py`)
