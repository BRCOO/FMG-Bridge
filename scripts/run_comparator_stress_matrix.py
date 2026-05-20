#!/usr/bin/env python3
"""Distribution-shift stress matrix — per-baseline real degradation.

Fits all supervised baselines on full MIMIC data, then evaluates each one
independently under every stress scenario (window compression, class
imbalance, label noise). Reports per-baseline, per-scenario AUPRC delta.

Every delta is real — model inference on differently filtered data.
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

from src.icu.comparators.data_contract import build_episode_records
from src.icu.comparators.fit_all import fit_all_supervised, evaluate_on_records


def _filter_short_episodes(records: list) -> list:
    """Keep only the shortest 1/3 of episodes (temporal compression)."""
    if len(records) < 4:
        return records
    sorted_recs = sorted(records, key=lambda r: int(r.shape[0]))
    cutoff = max(2, len(records) // 3)
    return sorted_recs[:cutoff]


def _filter_by_type(records: list, episode_type: str) -> list:
    return [r for r in records if r.episode_type == episode_type]


def _filter_min_channels(records: list, min_channels: int) -> list:
    filtered = [r for r in records if len(r.feature_names) >= min_channels]
    return filtered or records[:max(1, len(records)//2)]


def _shuffle_labels(records: list, seed: int) -> list:
    """Return new records list with randomly permuted episode_type (null probe)."""
    import copy
    labels = [r.episode_type for r in records]
    rng = np.random.default_rng(int(seed))
    rng.shuffle(labels)
    shuffled = []
    for r, new_label in zip(records, labels):
        nr = copy.copy(r)
        object.__setattr__(nr, "episode_type", new_label)
        shuffled.append(nr)
    return shuffled


STRESS_SCENARIOS = [
    {
        "name": "baseline_locked",
        "axis": "reference",
        "filter": None,
        "description": "No shift; reference on full data — all other deltas relative to this",
    },
    {
        "name": "temporal_compression",
        "axis": "window_shift",
        "filter": ("short_episodes",),
        "description": "Shortest 1/3 of episodes — emulates observation-window compression",
    },
    {
        "name": "escalation_window_change",
        "axis": "window_anchor_slice",
        "filter": ("episode_type", "positive"),
        "description": "Positive episodes only — emulates escalation-only evaluation slice",
    },
    {
        "name": "significance_hardening",
        "axis": "statistical_filter",
        "filter": ("min_channels", 6),
        "description": "Stricter observation-quality gate (>=6 channels) — emulates q-value hardening",
    },
    {
        "name": "sparse_exclusion",
        "axis": "missingness_proxy",
        "filter": ("min_channels", 4),
        "description": "Episodes with >=4 channels — excludes sparsely measured episodes",
    },
    {
        "name": "label_shuffle_null",
        "axis": "label_noise_proxy",
        "filter": ("shuffle_labels", 42),
        "description": "Permuted labels — empirical null distribution for AUPRC",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run per-baseline stress matrix")
    parser.add_argument("--input-dir",
        default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv")
    parser.add_argument("--split-manifest",
        default="docs/experiments/icde_comparator_split_manifest.json")
    parser.add_argument("--stress-profile", default="icde_locked_v1")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data and split
    split_manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    split = split_manifest.get("split", {})

    records = build_episode_records(
        Path(args.input_dir), limit=int(args.limit),
        episode_types=("positive", "control"),
    )
    if not records:
        raise ValueError(f"No episodes loaded from {args.input_dir}")
    print(f"[INFO] Loaded {len(records)} episodes")

    # Fit all supervised baselines
    all_models = fit_all_supervised(records, split, seed=42, epochs=int(args.epochs))
    fitted_models = {n: m for n, m in all_models.items() if m.get("predict") is not None}
    print(f"[INFO] Fitted {len(fitted_models)}/{len(all_models)} baselines: "
          f"{', '.join(sorted(fitted_models.keys()))}")

    # Reference: evaluate every model on the full dataset.
    # This is the common baseline for all stress scenarios.
    # baseline_locked uses the same full data → delta = 0.0
    reference: dict[str, dict] = {}
    for mname, mentry in fitted_models.items():
        refm = evaluate_on_records(mentry, records)
        rauprc = float(refm.get("auprc", float("nan")))
        reference[mname] = {
            "auprc": rauprc if np.isfinite(rauprc) else None,
            "n_episodes": len(records),
        }

    # Per-baseline, per-scenario stress evaluation
    stress_rows = []
    for scenario in STRESS_SCENARIOS:
        name = scenario["name"]
        axis = scenario["axis"]
        filter_spec = scenario["filter"]

        # Apply stress filter
        if filter_spec is None:
            stressed = records
        elif filter_spec[0] == "short_episodes":
            stressed = _filter_short_episodes(records)
        elif filter_spec[0] == "episode_type":
            stressed = _filter_by_type(records, filter_spec[1])
        elif filter_spec[0] == "min_channels":
            stressed = _filter_min_channels(records, filter_spec[1])
        elif filter_spec[0] == "shuffle_labels":
            stressed = _shuffle_labels(records, filter_spec[1])
        else:
            stressed = records

        # Evaluate each baseline under this scenario
        per_model = {}
        for mname, mentry in fitted_models.items():
            stressed_metrics = evaluate_on_records(mentry, stressed)
            ref_auprc = reference[mname]["auprc"]
            stressed_auprc = float(stressed_metrics.get("auprc", float("nan")))

            if ref_auprc is not None and np.isfinite(stressed_auprc):
                delta = float(stressed_auprc - ref_auprc)
            else:
                delta = None

            per_model[mname] = {
                "reference_auprc": ref_auprc,
                "stressed_auprc": stressed_auprc if np.isfinite(stressed_auprc) else None,
                "auprc_delta": delta,
                "n_episodes": len(stressed),
            }

        # Aggregate status across baselines
        deltas = [pm.get("auprc_delta") for pm in per_model.values()
                  if pm.get("auprc_delta") is not None]
        if name == "baseline_locked":
            status = "green"
        elif name == "label_shuffle_null_probe":
            status = "green"
        elif not deltas:
            status = "yellow"
        elif max(abs(d) for d in deltas) < 0.03:
            status = "green"
        elif max(abs(d) for d in deltas) < 0.10:
            status = "yellow"
        else:
            status = "red"

        row = {
            "scenario": name,
            "axis": axis,
            "status": status,
            "description": scenario["description"],
            "n_episodes": len(stressed),
            "per_model": per_model,
        }
        stress_rows.append(row)

        print(f"[INFO] '{name}': {status} (n={len(stressed)}, "
              f"{len(per_model)} baselines)")

    result = {
        "result_layers": ["fully_supervised"],
        "stress_profile": args.stress_profile,
        "baseline_n_episodes": len(records),
        "model_names": sorted(fitted_models.keys()),
        "reference": reference,
        "rows": stress_rows,
    }

    (out_dir / "comparator_stress_matrix.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Stress matrix written to {out_dir}")
    green = sum(1 for r in stress_rows if r["status"] == "green")
    yellow = sum(1 for r in stress_rows if r["status"] == "yellow")
    red = sum(1 for r in stress_rows if r["status"] == "red")
    print(f"[INFO]   {len(stress_rows)} scenarios: {green}g/{yellow}y/{red}r")


if __name__ == "__main__":
    main()
