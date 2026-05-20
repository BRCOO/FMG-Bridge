#!/usr/bin/env python3
"""Freeze a patient-grouped (subject_id) episode split manifest for ICDE baselines.

Usage:
    python scripts/freeze_icde_comparator_split_manifest.py \
        --input-dir data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv \
        --seed 11 \
        --out-path docs/experiments/icde_comparator_split_manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import (
    build_episode_records,
    build_split_manifest,
    split_episode_records,
    write_split_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze a patient-grouped (subject_id) episode split manifest"
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Path to the processed MIMIC dataset directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="Random seed for reproducible split",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of episodes for training",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of episodes for validation",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of episodes for testing",
    )
    parser.add_argument(
        "--out-path",
        required=True,
        help="Output path for the frozen split manifest JSON",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit the number of episodes loaded (0 = no limit)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        parser.error(f"input directory does not exist: {input_dir}")

    records = build_episode_records(input_dir, limit=args.limit)
    if not records:
        parser.error(f"no episode records found in: {input_dir}")

    split = split_episode_records(
        records,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    manifest = {
        "name": "patient_split_v1",
        "group_key": "subject_id",
        "membership_unit": "episode_id",
        "source_dataset": str(input_dir),
        "split": {
            "seed": args.seed,
            "train": sorted(split["train"]),
            "val": sorted(split["val"]),
            "test": sorted(split["test"]),
        },
        "counts": {
            "episodes_train": len(split["train"]),
            "episodes_val": len(split["val"]),
            "episodes_test": len(split["test"]),
            "episodes_total": len(split["train"]) + len(split["val"]) + len(split["test"]),
        },
    }

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Wrote split manifest to {out_path}")
    print(f"  train={manifest['counts']['episodes_train']}, "
          f"val={manifest['counts']['episodes_val']}, "
          f"test={manifest['counts']['episodes_test']}")


if __name__ == "__main__":
    main()
