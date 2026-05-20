#!/usr/bin/env python3
"""Compute Track A mechanism-quality evidence from a discovery bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import build_episode_records
from src.icu.comparators.mechanism_quality import compute_track_a_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run mechanism-quality audit from a discovery bundle")
    parser.add_argument(
        "--input-dir",
        default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv",
        help="Processed internal cohort directory",
    )
    parser.add_argument("--discovery-bundle", required=True, help="Path to comparator_discovery_bundle.json")
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--limit", type=int, default=120, help="Episode limit used to rebuild record metadata")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    bundle_path = Path(args.discovery_bundle)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = build_episode_records(
        input_dir,
        limit=int(args.limit),
        episode_types=("positive", "control"),
    )
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    result = compute_track_a_summary(
        bundle.get("episode_level_firings", {}),
        bundle.get("labels", {}),
        bundle.get("paper_rows", {}),
        records,
    )

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"[INFO] Mechanism-quality written to {out_path}")
    print("anchor_lift:", result.get("anchor_lift", {}).get("lift"))
    print("lead_time_concentration:", result.get("lead_time_concentration", {}).get("concentration"))
    print("rank_stability_spearman:", result.get("cross_cohort_rank_stability", {}).get("spearman_mean"))
    redundancy = result.get("redundancy_penalty", {})
    for method in ("PrefixSpan", "RuleGrowth", "Matrix Profile", "Shapelet"):
        print(f"{method}_top5_penalty:", redundancy.get(method, {}).get("top5", {}).get("penalty"))


if __name__ == "__main__":
    main()
