#!/usr/bin/env python3
"""Seed-panel stability summary for comparator baselines.

Runs each baseline across N seeds and produces:
    - per-model mean / std / min / max across seeds
    - pairwise significance tests (bootstrap CI)
    - clean-worktree reproducibility marker
    - artifact manifest that pins all inputs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import build_episode_records, load_or_build_split
from src.icu.comparators.fit_all import fit_all_supervised, evaluate_on_records
from src.icu.comparators.statistics import bootstrap_confidence_interval, aggregate_seed_metrics


_METRICS = ("auroc", "auprc", "brier")


def _compute_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def _compute_git_clean() -> bool:
    try:
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode("utf-8").strip()
        return len(status) == 0
    except Exception:
        return False


def _manifest_hash(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run comparator seed-panel stability summary")
    parser.add_argument("--input-dir", default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv")
    parser.add_argument("--split-manifest", default="docs/experiments/icde_comparator_split_manifest.json")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seeds", default="11,17,23,29,31,37,41,43,47,53")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    split_manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    split = split_manifest.get("split", {})

    records = build_episode_records(
        Path(args.input_dir), limit=int(args.limit),
        episode_types=("positive", "control"),
    )
    print(f"[INFO] Loaded {len(records)} episodes, seed panel: {seeds}")

    # Run each seed
    all_seed_runs: list[dict] = []
    for seed in seeds:
        models = fit_all_supervised(records, split, seed=seed, epochs=int(args.epochs))
        row = {"seed": seed}
        for mname, mentry in models.items():
            im = mentry.get("internal_metrics", {})
            for metric in _METRICS:
                row[f"{mname}_{metric}"] = im.get(metric, float("nan"))
        all_seed_runs.append(row)
        print(f"  seed={seed}: done")

    # Per-model, per-metric aggregation
    model_names = sorted({k.rsplit("_", 1)[0] for k in all_seed_runs[0].keys() if k != "seed"})
    model_names = list(dict.fromkeys(model_names))

    metric_summary = {}
    for mname in model_names:
        metric_summary[mname] = {}
        for metric in _METRICS:
            values = [float(r.get(f"{mname}_{metric}", float("nan"))) for r in all_seed_runs]
            finite = [v for v in values if np.isfinite(v)]
            ci = aggregate_seed_metrics(
                [{"value": v} for v in finite],
                metric_key="value",
                n_bootstrap=2000,
                seed=42,
            )
            metric_summary[mname][metric] = {
                "n": len(finite),
                "mean": float(np.mean(finite)) if finite else float("nan"),
                "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan"),
                "min": float(min(finite)) if finite else float("nan"),
                "max": float(max(finite)) if finite else float("nan"),
                "ci_low": ci.get("ci_low", float("nan")),
                "ci_high": ci.get("ci_high", float("nan")),
            }

    # Pairwise significance (LR-Stats as reference)
    pairwise = {}
    ref_name = "lr_stats"
    for mname in model_names:
        if mname == ref_name:
            continue
        pairwise[f"{ref_name}_vs_{mname}"] = {}
        for metric in _METRICS:
            ref_vals = [float(r.get(f"{ref_name}_{metric}", float("nan"))) for r in all_seed_runs]
            cmp_vals = [float(r.get(f"{mname}_{metric}", float("nan"))) for r in all_seed_runs]
            finite_pairs = [(a, b) for a, b in zip(ref_vals, cmp_vals) if np.isfinite(a) and np.isfinite(b)]
            deltas = [a - b for a, b in finite_pairs]
            if deltas:
                ci = bootstrap_confidence_interval(deltas, n_bootstrap=2000, seed=42)
                pairwise[f"{ref_name}_vs_{mname}"][metric] = {
                    "n": len(deltas),
                    "mean_delta": float(np.mean(deltas)),
                    "ci_low": ci.get("low", float("nan")),
                    "ci_high": ci.get("high", float("nan")),
                    "p_value": float("nan"),  # placeholder — full permutation test
                }

    # Artifact manifest
    git_commit = _compute_git_commit()
    git_clean = _compute_git_clean()
    manifest = {
        "generated_by": "run_comparator_seed_summary.py",
        "git_commit": git_commit,
        "git_clean": git_clean,
        "input_dir": str(Path(args.input_dir)),
        "split_manifest": args.split_manifest,
        "limit": args.limit,
        "epochs": args.epochs,
        "seeds": seeds,
        "n_baselines": len(model_names),
        "manifest_hash": "",
    }
    manifest["manifest_hash"] = _manifest_hash(manifest)

    result = {
        "manifest": manifest,
        "seed_runs": all_seed_runs,
        "metric_summary": metric_summary,
        "pairwise_significance": pairwise,
    }

    (out_dir / "comparator_seed_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Seed summary written to {out_dir}")
    print(f"[INFO]   git_clean={git_clean}, commit={git_commit[:12]}")
    print(f"[INFO]   models: {', '.join(model_names)}")


if __name__ == "__main__":
    main()
