#!/usr/bin/env python3
"""Evaluate the frozen bridge separately per mining method.

Consumes the episode-level discovery bundle and produces a bridge summary
where each mining baseline (PrefixSpan, RuleGrowth, Matrix Profile) has its
own bridge result — separate logistic probe, separate test metrics.

The bundle's episode_level_firings has structure:
    firings[split][episode_id][program_id] = {"score": ..., "method": "prefixspan"}

We split by method before calling fit_frozen_bridge so that each method's
bridge is independent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.bridge import fit_frozen_bridge


PAPER_METHOD_MAP = {
    "prefixspan": "PrefixSpan",
    "rulegrowth": "RuleGrowth",
    "matrix_profile": "Matrix Profile",
    "shapelet": "Shapelet",
}


def _split_firings_by_method(
    firings: dict[str, dict[str, dict]],
    expected_methods: set[str] | None = None,
) -> dict[str, dict[str, dict[str, dict]]]:
    """Split episode-level firings into per-method maps.

    Returns:
        {method_name: {split_name: {episode_id: {program_id: {score: ...}}}}}
    """
    methods = set(expected_methods or set())
    for split_name, episodes in firings.items():
        for eid, programs in episodes.items():
            for pid, pdata in programs.items():
                m = pdata.get("method", "unknown")
                methods.add(m)

    result: dict[str, dict[str, dict[str, dict]]] = {}
    for method in methods:
        result[method] = {}
        for split_name, episodes in firings.items():
            result[method][split_name] = {}
            for eid, programs in episodes.items():
                method_progs = {
                    pid: pdata for pid, pdata in programs.items()
                    if pdata.get("method") == method
                }
                result[method][split_name][eid] = method_progs
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen bridge per mining method"
    )
    parser.add_argument("--discovery-bundle", required=True)
    parser.add_argument("--execution-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = json.loads(Path(args.discovery_bundle).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.execution_manifest).read_text(encoding="utf-8"))

    episode_firings = bundle.get("episode_level_firings", {})
    labels = bundle.get("labels", {"train": [], "val": [], "test": []})

    # Split firings by method
    per_method_firings = _split_firings_by_method(
        episode_firings,
        expected_methods=set(PAPER_METHOD_MAP.keys()),
    )

    if not per_method_firings:
        print("[WARN] No per-method firings found; writing empty bridge summary")
        result = {
            "paper_rows": {},
            "bridge": {},
        }
        (out_dir / "comparator_bridge_summary.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return

    paper_rows = {}
    raw_bridges = {}

    for method_key in sorted(per_method_firings.keys()):
        mf = per_method_firings[method_key]
        paper_name = PAPER_METHOD_MAP.get(method_key, method_key)

        bridge = fit_frozen_bridge(
            train_programs=mf.get("train", {}),
            val_programs=mf.get("val", {}),
            test_programs=mf.get("test", {}),
            labels=labels,
            manifest=manifest,
        )

        paper_rows[paper_name] = bridge
        raw_bridges[method_key] = bridge

        tm = bridge.get("test_metrics", {})
        print(f"[INFO] Bridge for '{paper_name}': "
              f"selected_c={bridge.get('selected_c')}, "
              f"test AUPRC={tm.get('auprc', 'N/A')}, "
              f"test ECE={tm.get('ece', 'N/A')}")

    result = {
        "paper_rows": paper_rows,
        "bridge": raw_bridges,
    }

    (out_dir / "comparator_bridge_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Bridge eval written to {out_dir}")
    print(f"[INFO]   methods: {', '.join(paper_rows.keys())}")


if __name__ == "__main__":
    main()
