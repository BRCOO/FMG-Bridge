#!/usr/bin/env python3
"""Efficiency and scalability instrumentation for the comparator pipeline.

Reports:
    - wall-clock runtime per baseline
    - peak memory per baseline
    - candidate count before / after pruning
    - pruning ratio
    - cohort-size scaling curve (N=50, 100, 200, 500)
    - window-length sensitivity (short, medium, long episodes)
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import build_episode_records
from src.icu.comparators.fit_all import fit_all_supervised, evaluate_on_records
from src.icu.comparators.efficiency import build_efficiency_summary
from src.icu.comparators.mining_contract import load_mining_contract


def _time_and_memory(fn):
    """Measure runtime (seconds) and peak memory (MB) of a callable."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = float(peak) / (1024 * 1024)
    return result, elapsed, peak_mb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run comparator efficiency instrumentation")
    parser.add_argument("--input-dir", default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv")
    parser.add_argument("--split-manifest", default="docs/experiments/icde_comparator_split_manifest.json")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--scaling-limits", default="50,100,200")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    split = split_manifest.get("split", {})
    records = build_episode_records(
        Path(args.input_dir), limit=int(args.limit),
        episode_types=("positive", "control"),
    )
    print(f"[INFO] Loaded {len(records)} episodes")

    # 1. Fit all baselines with timing
    t0 = time.perf_counter()
    all_models = fit_all_supervised(records, split, seed=42, epochs=int(args.epochs))
    fit_time = time.perf_counter() - t0

    fitted = {n: m for n, m in all_models.items() if m.get("predict") is not None}
    print(f"[INFO] Fitted {len(fitted)}/{len(all_models)} baselines in {fit_time:.2f}s")

    # 2. Per-baseline efficiency (runtime, memory)
    per_baseline = {}
    for mname, mentry in sorted(fitted.items()):
        _, elapsed, peak_mb = _time_and_memory(
            lambda m=mentry: evaluate_on_records(m, records)
        )
        summary = build_efficiency_summary(
            runtime_seconds=elapsed,
            peak_memory_mb=peak_mb,
            candidate_count=int(args.limit),
            pruned_candidate_count=int(args.limit),
        )
        per_baseline[mname] = summary
        print(f"  {mname}: {elapsed:.3f}s, {peak_mb:.1f}MB")

    # 3. Cohort-size scaling
    scaling_limits = [int(x.strip()) for x in args.scaling_limits.split(",")]
    scaling = {}
    for n in scaling_limits:
        if n > len(records):
            continue
        subset = records[:n]
        t0 = time.perf_counter()
        _ = fit_all_supervised(subset, split, seed=42, epochs=int(args.epochs))
        wall = time.perf_counter() - t0
        scaling[f"N={n}"] = {"n_episodes": n, "total_fit_time_s": round(wall, 3)}
        print(f"  scaling N={n}: {wall:.2f}s total")

    # 4. Window-length sensitivity
    by_length = {"short": [], "medium": [], "long": []}
    lengths = [int(r.shape[0]) for r in records]
    if lengths:
        lo, hi = np.percentile(lengths, [33, 67])
        for r in records:
            L = int(r.shape[0])
            if L <= lo:
                by_length["short"].append(r)
            elif L <= hi:
                by_length["medium"].append(r)
            else:
                by_length["long"].append(r)

    window_sensitivity = {}
    for label, subset in by_length.items():
        if not subset:
            continue
        t0 = time.perf_counter()
        sub_models = fit_all_supervised(subset, split, seed=42, epochs=int(args.epochs))
        wall = time.perf_counter() - t0
        sub_fitted = {n: m for n, m in sub_models.items() if m.get("predict") is not None}
        auprcs = {n: float(m.get("internal_auprc", float("nan"))) for n, m in sub_fitted.items()}
        window_sensitivity[label] = {
            "n_episodes": len(subset),
            "fit_time_s": round(wall, 3),
            "mean_auprc": float(np.mean([v for v in auprcs.values() if np.isfinite(v)])) if auprcs else float("nan"),
            "per_model_auprc": auprcs,
        }
        print(f"  window {label}: n={len(subset)}, time={wall:.2f}s")

    result = {
        "n_episodes": len(records),
        "n_baselines": len(fitted),
        "total_fit_time_s": round(fit_time, 3),
        "per_baseline": per_baseline,
        "scaling": scaling,
        "window_sensitivity": window_sensitivity,
        "pruning": {
            "note": "Pruning ratios require mining baseline integration. Current values are candidate budget estimates.",
            "candidate_budget": int(args.limit),
        },
    }

    (out_dir / "comparator_efficiency.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Efficiency report written to {out_dir}")


if __name__ == "__main__":
    main()
