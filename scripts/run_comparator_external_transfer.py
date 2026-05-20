#!/usr/bin/env python3
"""External transfer -- per-baseline real inference on eICU and HiRID-ext.

Fits all supervised baselines on internal MIMIC data, then evaluates
each one independently on each external cohort. Reports per-model,
per-cohort AUPRC and internal-to-external drop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import build_episode_records, load_or_build_split
from src.icu.comparators.fit_all import fit_all_supervised, evaluate_on_records


def _load_cohorts(cohort_config_path: Path) -> list[dict]:
    payload = json.loads(cohort_config_path.read_text(encoding="utf-8"))
    return payload.get("cohorts", [])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run per-baseline external transfer")
    parser.add_argument("--execution-manifest", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--transfer-manifest", required=True)
    parser.add_argument("--cohort-config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--input-dir",
        default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seeds", default="11")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transfer_manifest = json.loads(Path(args.transfer_manifest).read_text(encoding="utf-8"))
    split_manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    split = split_manifest.get("split", {})

    report_fields = transfer_manifest.get(
        "report_fields",
        ["dropped_feature_count", "retained_dimension_ratio", "prevalence_shift"],
    )

    # Load internal data and fit all supervised baselines
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Internal input not found: {input_dir}")

    internal_records = build_episode_records(
        input_dir, limit=int(args.limit), episode_types=("positive", "control"),
    )
    if not internal_records:
        raise ValueError("No internal records loaded")

    print(f"[INFO] Fitting all supervised baselines on {len(internal_records)} internal episodes...")
    all_models = fit_all_supervised(internal_records, split, seed=42, epochs=int(args.epochs))
    fitted_models = {n: m for n, m in all_models.items() if m.get("predict") is not None}
    print(f"[INFO] Fitted {len(fitted_models)}/{len(all_models)} baselines")

    # Load cohort config
    cohort_config_path = Path(args.cohort_config)
    if not cohort_config_path.exists():
        alt_paths = json.loads(Path(args.execution_manifest).read_text(encoding="utf-8")).get("external_cohort_configs", [])
        for p in alt_paths:
            candidate = Path(p)
            if candidate.exists():
                cohort_config_path = candidate
                break
    cohorts = _load_cohorts(cohort_config_path)

    # Per-baseline, per-cohort evaluation
    cohort_results: dict[str, dict] = {}
    for cohort in cohorts:
        name = str(cohort.get("name", "unknown"))
        input_dir_str = cohort.get("input", "")
        if not input_dir_str or not Path(input_dir_str).exists():
            cohort_results[name] = {
                "cohort": name, "status": "skipped_missing_input",
                "per_model": {},
            }
            print(f"[WARN] Skipping cohort '{name}': input not found at {input_dir_str}")
            continue

        ext_records = build_episode_records(
            Path(input_dir_str), limit=int(args.limit), episode_types=("positive", "control"),
        )
        if not ext_records:
            cohort_results[name] = {
                "cohort": name, "status": "no_records", "per_model": {},
            }
            print(f"[WARN] No records for cohort '{name}'")
            continue

        # Evaluate each baseline on this cohort
        per_model = {}
        for mname, mentry in fitted_models.items():
            ext_metrics = evaluate_on_records(mentry, ext_records)
            int_auprc = mentry.get("internal_auprc", float("nan"))
            ext_auprc = float(ext_metrics.get("auprc", float("nan")))

            if np.isfinite(int_auprc) and np.isfinite(ext_auprc) and int_auprc > 0 and ext_auprc > 0:
                drop = float(int_auprc - ext_auprc)
            else:
                drop = None

            per_model[mname] = {
                "internal_auprc": int_auprc if np.isfinite(int_auprc) else None,
                "external_auprc": ext_auprc if np.isfinite(ext_auprc) else None,
                "internal_to_external_drop": drop,
                "external_episode_count": len(ext_records),
            }

        cohort_results[name] = {
            "cohort": name,
            "status": "executed",
            "episode_count": len(ext_records),
            "per_model": per_model,
        }
        print(f"[INFO] Cohort '{name}': {len(ext_records)} episodes, "
              f"{len(per_model)} baselines evaluated")

    summary = {
        "internal": {
            "input_dir": str(input_dir),
            "n_episodes": len(internal_records),
            "per_model": {
                mname: {"internal_auprc": mentry.get("internal_auprc"),
                        "family": mentry.get("family")}
                for mname, mentry in fitted_models.items()
            },
        },
        "cohorts": cohort_results,
        "report_fields": report_fields,
        "model_names": sorted(fitted_models.keys()),
    }

    (out_dir / "comparator_transfer_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Transfer summary written to {out_dir}")
    print(f"[INFO]   baselines: {', '.join(sorted(fitted_models.keys()))}")
    print(f"[INFO]   cohorts: {', '.join(cohort_results.keys())}")


if __name__ == "__main__":
    main()
