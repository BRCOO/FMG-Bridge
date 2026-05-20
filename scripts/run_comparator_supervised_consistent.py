#!/usr/bin/env python3
"""Run a fit_all-based supervised pack consistent with transfer/stress artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import build_episode_records
from src.icu.comparators.fit_all import fit_all_supervised


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run supervised comparator pack with the fit_all backend"
    )
    parser.add_argument(
        "--input-dir",
        default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv",
    )
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    split = split_manifest.get("split", {})

    records = build_episode_records(
        Path(args.input_dir),
        limit=int(args.limit),
        episode_types=("positive", "control"),
    )
    if not records:
        raise ValueError("No records loaded for supervised pack")

    fitted = fit_all_supervised(
        records=records,
        split=split,
        seed=int(args.seed),
        epochs=int(args.epochs),
    )

    summary = {
        "dataset": {
            "input_dir": str(args.input_dir),
            "episode_count": int(len(records)),
            "backend": "fit_all_supervised",
            "seed": int(args.seed),
            "epochs": int(args.epochs),
        },
        "split_manifest_path": str(args.split_manifest),
        "models": {},
    }

    for model_name, payload in fitted.items():
        summary["models"][model_name] = {
            "family": payload.get("family", ""),
            "internal_auprc": payload.get("internal_auprc"),
            "metrics": {
                "test": payload.get("internal_metrics", {}),
            },
        }

    (out_dir / "comparator_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"[INFO] comparator summary: {out_dir / 'comparator_summary.json'}")
    print(f"[INFO] models: {', '.join(sorted(summary['models'].keys()))}")


if __name__ == "__main__":
    main()
