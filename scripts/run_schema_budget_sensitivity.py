#!/usr/bin/env python3
"""Run schema-loss and episode-budget sensitivity audits.

This audit is intentionally separate from the main comparator pack.  It answers
two reviewer-facing questions:

1. Is the seven-feature shared schema a brittle cherry-picked contract?
2. Do the conclusions depend on the 500/100 episode reporting budget?

The default runner uses the fast statistical references (LR-Stats and GBDT-Stats)
because the goal is sensitivity of the data contract, not a new supervised
leaderboard.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import (  # noqa: E402
    EpisodeRecord,
    build_episode_records,
    episode_record_to_dict,
    split_episode_records,
)
from src.icu.comparators.fit_all import _fit_gbdt, _fit_lr, evaluate_on_records  # noqa: E402


DEFAULT_SHARED_CORE = ("HR", "RR", "SpO2", "MAP", "Lactate", "Creatinine", "vasopressor_on")
DEFAULT_CORE_12 = (
    "HR",
    "RR",
    "SpO2",
    "SBP",
    "DBP",
    "MAP",
    "Temp",
    "Lactate",
    "pH",
    "Creatinine",
    "Glucose",
    "vasopressor_on",
)
RANDOM_DROP_LEVELS = (10, 20, 30, 40, 50, 60, 70)
BLOCK_DROP_FEATURES = {
    "renal": ("Creatinine", "urine_output"),
    "respiratory": ("RR", "SpO2", "ventilation_on"),
    "hemodynamic": ("HR", "SBP", "DBP", "MAP", "vasopressor_on"),
}
DEFAULT_MODELS = ("lr_stats", "gbdt_stats")
MODEL_FITTERS = {
    "lr_stats": _fit_lr,
    "gbdt_stats": _fit_gbdt,
}


def _parse_csv_ints(value: str) -> list[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _parse_csv_strings(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _labels(records: list[EpisodeRecord]) -> np.ndarray:
    return np.asarray([1 if r.episode_type == "positive" else 0 for r in records], dtype=int)


def _class_summary(records: list[EpisodeRecord]) -> dict:
    y = _labels(records)
    return {
        "n_episodes": int(len(records)),
        "n_positive": int(np.sum(y == 1)),
        "n_control": int(np.sum(y == 0)),
        "positive_ratio": float(np.mean(y)) if y.size else float("nan"),
    }


def _schema_specs(
    all_features: Iterable[str],
    shared_core: Iterable[str],
    seed: int,
) -> dict[str, dict[str, Any]]:
    all_feature_tuple = tuple(str(f) for f in all_features)
    all_feature_set = set(all_feature_tuple)
    shared = tuple(str(f) for f in shared_core if str(f) in all_feature_set)
    core_12 = tuple(str(f) for f in DEFAULT_CORE_12 if str(f) in all_feature_set)

    specs: dict[str, dict[str, Any]] = {
        "shared_core_7": {
            "features": shared,
            "schema_family": "core",
            "drop_type": "none",
            "description": "Seven-feature shared transfer core.",
        },
        "core_12": {
            "features": core_12,
            "schema_family": "core",
            "drop_type": "none",
            "description": "Twelve-feature expanded common schema.",
        },
        "full_internal_18": {
            "features": all_feature_tuple,
            "schema_family": "full",
            "drop_type": "none",
            "description": "Full 18-feature internal schema used by the processed extracts.",
        },
    }
    for feature in shared:
        specs[f"drop_{feature}"] = {
            "features": tuple(f for f in shared if f != feature),
            "schema_family": "leave_one_core",
            "drop_type": "single_feature",
            "dropped_features": [feature],
            "description": f"Shared core with {feature} removed.",
        }

    rng = np.random.default_rng(int(seed))
    all_array = np.asarray(all_feature_tuple, dtype=object)
    for pct in RANDOM_DROP_LEVELS:
        drop_n = int(round(len(all_feature_tuple) * (float(pct) / 100.0)))
        drop_n = max(1, min(len(all_feature_tuple) - 1, drop_n))
        dropped = set(str(v) for v in rng.choice(all_array, size=drop_n, replace=False).tolist())
        retained = tuple(f for f in all_feature_tuple if f not in dropped)
        specs[f"random_drop_{pct}"] = {
            "features": retained,
            "schema_family": "random_drop",
            "drop_type": "random_feature_attrition",
            "drop_percent": int(pct),
            "dropped_features": sorted(dropped),
            "description": f"Seeded random {pct}% feature drop from the 18-feature schema.",
        }

    for block_name, block_features in BLOCK_DROP_FEATURES.items():
        dropped = [feature for feature in block_features if feature in all_feature_set]
        retained = tuple(f for f in all_feature_tuple if f not in set(dropped))
        specs[f"block_drop_{block_name}"] = {
            "features": retained,
            "schema_family": "block_drop",
            "drop_type": "clinical_subsystem_block",
            "dropped_features": dropped,
            "description": f"Block deletion of the {block_name} subsystem.",
        }

    proxy_drop = [feature for feature in ("SBP", "DBP", "Temp", "pH", "Glucose", "urine_output") if feature in all_feature_set]
    specs["cohort_specific_missingness_proxy"] = {
        "features": all_feature_tuple,
        "schema_family": "cohort_missingness",
        "drop_type": "external_feature_masking",
        "externally_masked_features": proxy_drop,
        "description": (
            "Full internal schema with selected externally unavailable features masked as wholly missing "
            "for transfer cohorts while preserving bridge dimensionality."
        ),
    }
    return specs


def _materialize_schema_records(
    records: list[EpisodeRecord],
    out_dir: Path,
    dataset_name: str,
    schema_name: str,
    selected_features: tuple[str, ...],
    mask_features: Iterable[str] = (),
) -> list[EpisodeRecord]:
    """Create feature-subset episode files and return matching EpisodeRecord objects."""
    target_dir = out_dir / "cache" / dataset_name / schema_name
    target_dir.mkdir(parents=True, exist_ok=True)
    selected_set = set(selected_features)
    mask_set = set(str(f) for f in mask_features if str(f) in selected_set)

    subset_records: list[EpisodeRecord] = []
    index_rows: list[dict] = []

    for record in records:
        feature_names = tuple(record.feature_names)
        feature_to_idx = {name: idx for idx, name in enumerate(feature_names)}
        missing = [name for name in selected_features if name not in feature_to_idx]
        if missing:
            continue

        indices = [feature_to_idx[name] for name in selected_features]
        data_target = target_dir / f"shock_episode_{record.episode_id}.npy"
        mask_target = target_dir / f"shock_episode_{record.episode_id}_missing_mask.npy"
        meta_target = target_dir / f"shock_episode_{record.episode_id}.json"

        if not data_target.exists() or not mask_target.exists() or not meta_target.exists():
            matrix = np.load(record.data_path)
            mask = np.load(record.mask_path)
            matrix_subset = matrix[:, indices].copy()
            mask_subset = mask[:, indices].copy()
            if mask_set:
                local_feature_to_idx = {name: idx for idx, name in enumerate(selected_features)}
                for feature in sorted(mask_set):
                    feature_idx = local_feature_to_idx.get(feature)
                    if feature_idx is None:
                        continue
                    matrix_subset[:, feature_idx] = 0.0
                    mask_subset[:, feature_idx] = True
            np.save(data_target, matrix_subset)
            np.save(mask_target, mask_subset)
            meta = json.loads(record.meta_path.read_text(encoding="utf-8"))
            meta["feature_names"] = list(selected_features)
            meta["shape"] = [int(matrix.shape[0]), int(len(indices))]
            meta["missing_mask_file"] = mask_target.name
            if mask_set:
                meta["schema_loss_simulated_wholly_missing_features"] = sorted(mask_set)
            for key in ("intervention_features", "missingness_features", "observation_density_features"):
                if isinstance(meta.get(key), list):
                    meta[key] = [name for name in meta[key] if name in selected_set]
            meta_target.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        new_record = replace(
            record,
            data_path=data_target,
            meta_path=meta_target,
            mask_path=mask_target,
            feature_names=tuple(selected_features),
            shape=(int(record.shape[0]), int(len(selected_features))),
        )
        subset_records.append(new_record)
        row = episode_record_to_dict(new_record)
        row["missing_mask_file"] = mask_target.name
        index_rows.append(row)

    (target_dir / "shock_episode_index.json").write_text(json.dumps(index_rows, indent=2), encoding="utf-8")
    return subset_records


def _fit_selected(records: list[EpisodeRecord], split: dict, model_names: list[str], seed: int) -> dict[str, dict]:
    fitted: dict[str, dict] = {}
    for model_name in model_names:
        if model_name not in MODEL_FITTERS:
            raise ValueError(f"unsupported sensitivity model: {model_name}")
        result = MODEL_FITTERS[model_name](records, split, seed)
        result["model_name"] = model_name
        result["family"] = "statistical"
        fitted[model_name] = result
    return fitted


def _evaluate_models(
    fitted: dict[str, dict],
    internal_records: list[EpisodeRecord],
    external_sets: dict[str, list[EpisodeRecord]],
) -> list[dict]:
    rows: list[dict] = []
    for model_name, model_entry in fitted.items():
        internal_metrics = evaluate_on_records(model_entry, internal_records)
        row = {
            "model": model_name,
            "internal_auprc": _safe_float(internal_metrics.get("auprc")),
            "internal_auroc": _safe_float(internal_metrics.get("auroc")),
            "internal_count": int(internal_metrics.get("count", len(internal_records))),
        }
        external_auprcs = []
        for cohort_name, cohort_records in external_sets.items():
            metrics = evaluate_on_records(model_entry, cohort_records)
            auprc = _safe_float(metrics.get("auprc"))
            row[f"{cohort_name}_auprc"] = auprc
            row[f"{cohort_name}_count"] = int(metrics.get("count", len(cohort_records)))
            if np.isfinite(auprc):
                external_auprcs.append(auprc)
        row["min_external_auprc"] = float(min(external_auprcs)) if external_auprcs else float("nan")
        if np.isfinite(row["internal_auprc"]) and external_auprcs:
            row["worst_internal_minus_external"] = float(row["internal_auprc"] - min(external_auprcs))
        else:
            row["worst_internal_minus_external"] = float("nan")
        rows.append(row)
    return rows


def _safe_float(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value


def _summarize(schema_rows: list[dict], budget_rows: list[dict]) -> dict:
    shared_rows = [r for r in schema_rows if r["schema"] == "shared_core_7"]
    drop_rows = [r for r in schema_rows if r["schema"].startswith("drop_")]
    full_rows = [r for r in schema_rows if r["schema"] == "full_internal_18"]
    core12_rows = [r for r in schema_rows if r["schema"] == "core_12"]
    random_rows = [r for r in schema_rows if r.get("schema_family") == "random_drop"]
    block_rows = [r for r in schema_rows if r.get("schema_family") == "block_drop"]
    cohort_missing_rows = [r for r in schema_rows if r["schema"] == "cohort_specific_missingness_proxy"]

    def _mean_metric(rows: list[dict], key: str) -> float:
        vals = [_safe_float(r.get(key)) for r in rows]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    shared_internal = _mean_metric(shared_rows, "internal_auprc")
    full_internal = _mean_metric(full_rows, "internal_auprc")
    core12_internal = _mean_metric(core12_rows, "internal_auprc")
    drop_internal = _mean_metric(drop_rows, "internal_auprc")
    random_internal = _mean_metric(random_rows, "internal_auprc")
    block_internal = _mean_metric(block_rows, "internal_auprc")
    cohort_missing_external = _mean_metric(cohort_missing_rows, "min_external_auprc")

    random_by_level: dict[str, dict] = {}
    for pct in sorted({int(r.get("drop_percent", -1)) for r in random_rows if int(r.get("drop_percent", -1)) >= 0}):
        rows = [r for r in random_rows if int(r.get("drop_percent", -1)) == pct]
        random_by_level[str(pct)] = {
            "mean_internal_auprc": _mean_metric(rows, "internal_auprc"),
            "mean_min_external_auprc": _mean_metric(rows, "min_external_auprc"),
            "n_rows": len(rows),
        }

    block_by_subsystem: dict[str, dict] = {}
    for schema in sorted({str(r.get("schema")) for r in block_rows}):
        rows = [r for r in block_rows if str(r.get("schema")) == schema]
        block_by_subsystem[schema] = {
            "mean_internal_auprc": _mean_metric(rows, "internal_auprc"),
            "mean_min_external_auprc": _mean_metric(rows, "min_external_auprc"),
            "n_rows": len(rows),
        }

    budget_by_model: dict[str, dict] = {}
    for model in sorted({str(r["model"]) for r in budget_rows}):
        rows = [r for r in budget_rows if r["model"] == model]
        internal_vals = [_safe_float(r.get("internal_auprc")) for r in rows]
        external_vals = [_safe_float(r.get("min_external_auprc")) for r in rows]
        internal_vals = [v for v in internal_vals if np.isfinite(v)]
        external_vals = [v for v in external_vals if np.isfinite(v)]
        budget_by_model[model] = {
            "internal_auprc_min": float(min(internal_vals)) if internal_vals else float("nan"),
            "internal_auprc_max": float(max(internal_vals)) if internal_vals else float("nan"),
            "internal_auprc_range": float(max(internal_vals) - min(internal_vals)) if internal_vals else float("nan"),
            "min_external_auprc_min": float(min(external_vals)) if external_vals else float("nan"),
            "min_external_auprc_max": float(max(external_vals)) if external_vals else float("nan"),
            "n_budget_points": len(rows),
        }

    return {
        "shared_core_mean_internal_auprc": shared_internal,
        "full_internal_mean_internal_auprc": full_internal,
        "full_minus_shared_internal_auprc": full_internal - shared_internal
        if np.isfinite(full_internal) and np.isfinite(shared_internal)
        else float("nan"),
        "core12_mean_internal_auprc": core12_internal,
        "core12_minus_shared_internal_auprc": core12_internal - shared_internal
        if np.isfinite(core12_internal) and np.isfinite(shared_internal)
        else float("nan"),
        "drop_one_mean_internal_auprc": drop_internal,
        "drop_one_minus_shared_internal_auprc": drop_internal - shared_internal
        if np.isfinite(drop_internal) and np.isfinite(shared_internal)
        else float("nan"),
        "random_drop_mean_internal_auprc": random_internal,
        "random_drop_minus_shared_internal_auprc": random_internal - shared_internal
        if np.isfinite(random_internal) and np.isfinite(shared_internal)
        else float("nan"),
        "random_drop_by_percent": random_by_level,
        "block_drop_mean_internal_auprc": block_internal,
        "block_drop_minus_shared_internal_auprc": block_internal - shared_internal
        if np.isfinite(block_internal) and np.isfinite(shared_internal)
        else float("nan"),
        "block_drop_by_subsystem": block_by_subsystem,
        "cohort_specific_missingness_mean_min_external_auprc": cohort_missing_external,
        "budget_by_model": budget_by_model,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run schema and budget sensitivity audit")
    parser.add_argument("--input-dir", default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv")
    parser.add_argument("--eicu-dir", default="data/processed/eicu")
    parser.add_argument("--hircid-dir", default="data/processed/hirid_rebuild/hirid")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--internal-budgets", default="100,250,500")
    parser.add_argument("--external-budget", type=int, default=100)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--models", default="lr_stats,gbdt_stats")
    parser.add_argument("--shared-core", default=",".join(DEFAULT_SHARED_CORE))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    internal_budgets = sorted(set(_parse_csv_ints(args.internal_budgets)))
    if not internal_budgets:
        raise ValueError("at least one internal budget is required")
    model_names = _parse_csv_strings(args.models)
    shared_core = tuple(_parse_csv_strings(args.shared_core))
    max_internal = max(internal_budgets)
    external_budget = int(args.external_budget)

    internal_records = build_episode_records(
        Path(args.input_dir), limit=max_internal, episode_types=("positive", "control")
    )
    eicu_records = build_episode_records(
        Path(args.eicu_dir), limit=external_budget, episode_types=("positive", "control")
    )
    hircid_records = build_episode_records(
        Path(args.hircid_dir), limit=external_budget, episode_types=("positive", "control")
    )
    if not internal_records:
        raise ValueError("no internal records loaded")
    if not eicu_records or not hircid_records:
        raise ValueError("both external cohorts must have records")

    all_features = tuple(internal_records[0].feature_names)
    schema_specs = _schema_specs(all_features, shared_core, seed=int(args.seed))

    schema_rows: list[dict] = []
    schema_record_sets: dict[str, dict[str, list[EpisodeRecord]]] = {}
    for schema_name, spec in schema_specs.items():
        selected_features = tuple(spec["features"])
        external_masked_features = tuple(spec.get("externally_masked_features", ()))
        schema_internal = _materialize_schema_records(
            internal_records, out_dir, "internal_mimic", schema_name, selected_features
        )
        schema_eicu = _materialize_schema_records(
            eicu_records,
            out_dir,
            "external_eicu",
            schema_name,
            selected_features,
            mask_features=external_masked_features,
        )
        schema_hircid = _materialize_schema_records(
            hircid_records,
            out_dir,
            "external_hircid",
            schema_name,
            selected_features,
            mask_features=external_masked_features,
        )
        schema_record_sets[schema_name] = {
            "internal": schema_internal,
            "external_eicu": schema_eicu,
            "external_hircid": schema_hircid,
        }

        split = split_episode_records(schema_internal, seed=int(args.seed))
        fitted = _fit_selected(schema_internal, split, model_names, seed=int(args.seed))
        eval_rows = _evaluate_models(
            fitted,
            schema_internal,
            {"external_eicu": schema_eicu, "external_hircid": schema_hircid},
        )
        for row in eval_rows:
            row.update(
                {
                    "schema": schema_name,
                    "n_features": len(selected_features),
                    "features": list(selected_features),
                    "schema_family": str(spec.get("schema_family", "")),
                    "drop_type": str(spec.get("drop_type", "")),
                    "drop_percent": spec.get("drop_percent"),
                    "dropped_features": list(spec.get("dropped_features", [])),
                    "externally_masked_features": list(external_masked_features),
                    "internal_budget": len(schema_internal),
                    "external_budget": external_budget,
                }
            )
            schema_rows.append(row)
        print(
            "[INFO] "
            f"schema {schema_name}: {len(selected_features)} features, "
            f"masked_external={len(external_masked_features)}, {len(eval_rows)} model rows"
        )

    budget_rows: list[dict] = []
    shared_sets = schema_record_sets["shared_core_7"]
    for budget in internal_budgets:
        budget_internal = shared_sets["internal"][:budget]
        split = split_episode_records(budget_internal, seed=int(args.seed))
        fitted = _fit_selected(budget_internal, split, model_names, seed=int(args.seed))
        eval_rows = _evaluate_models(
            fitted,
            budget_internal,
            {
                "external_eicu": shared_sets["external_eicu"],
                "external_hircid": shared_sets["external_hircid"],
            },
        )
        for row in eval_rows:
            row.update(
                {
                    "schema": "shared_core_7",
                    "n_features": len(schema_specs["shared_core_7"]["features"]),
                    "internal_budget": budget,
                    "external_budget": external_budget,
                }
            )
            budget_rows.append(row)
        print(f"[INFO] budget {budget}: {len(eval_rows)} model rows")

    result = {
        "contract": {
            "audit_name": out_dir.name,
            "models": model_names,
            "internal_budgets": internal_budgets,
            "external_budget": external_budget,
            "seed": int(args.seed),
            "shared_core": list(schema_specs["shared_core_7"]["features"]),
            "schema_specs": {
                name: {
                    key: value
                    for key, value in spec.items()
                    if key != "features"
                }
                | {"features": list(spec["features"])}
                for name, spec in schema_specs.items()
            },
            "all_internal_features": list(all_features),
            "interpretation": (
                "Sensitivity audit for the fixed data contract. Values are not a new supervised leaderboard; "
                "they test whether schema attrition and episode-budget choices qualitatively change the locked audit."
            ),
        },
        "dataset_summary": {
            "internal_loaded": _class_summary(internal_records),
            "external_eicu_loaded": _class_summary(eicu_records),
            "external_hircid_loaded": _class_summary(hircid_records),
        },
        "schema_sensitivity": {"rows": schema_rows},
        "episode_budget_sensitivity": {"rows": budget_rows},
        "summary": _summarize(schema_rows, budget_rows),
    }
    (out_dir / "schema_budget_sensitivity_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=True), encoding="utf-8"
    )
    print(f"[INFO] wrote {out_dir / 'schema_budget_sensitivity_summary.json'}")


if __name__ == "__main__":
    main()
