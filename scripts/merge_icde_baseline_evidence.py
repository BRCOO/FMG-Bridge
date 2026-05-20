#!/usr/bin/env python3
"""Merge all comparator evidence into one reproducible artifact bundle.

Consumes outputs from:
    - comparator supervised pack
    - comparator discovery pack
    - comparator bridge eval
    - comparator external transfer
    - comparator stress matrix

Produces a single icde_baseline_evidence.json consumed by the readiness protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PAPER_NAME_MAP = {
    "lr_stats": "LR-Stats",
    "gbdt_stats": "GBDT-Stats",
    "retain_seq": "RETAIN",
    "grud_lite": "GRU-D",
    "mtan_seq": "mTAN",
    "adacare_seq": "AdaCare",
    "strats_seq": "STraTS-supervised variant",
    "prefixspan": "PrefixSpan",
    "rulegrowth": "RuleGrowth",
    "matrix_profile": "Matrix Profile",
    "shapelet": "Shapelet",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge ICDE baseline evidence")
    parser.add_argument("--discovery-only", required=True)
    parser.add_argument("--supervised-pack", required=True)
    parser.add_argument("--discovery-bridge", required=True)
    parser.add_argument("--external-transfer", required=True)
    parser.add_argument("--stress-matrix", required=True)
    parser.add_argument("--mechanism-quality", default="")
    parser.add_argument("--efficiency", default="")
    parser.add_argument("--seed-summary", default="")
    parser.add_argument("--statistical-tests", default="")
    parser.add_argument("--subtype-generalization", default="")
    parser.add_argument("--component-ablation", default="")
    parser.add_argument("--schema-budget-sensitivity", default="")
    parser.add_argument("--strong-decoder-sanity", default="")
    parser.add_argument("--fmgbridge-budget-scalability", default="")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def _load_json(path_str: str) -> dict:
    path = Path(path_str)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    merged = {
        "result_layers": ["discovery_only", "discovery_bridge", "fully_supervised"],
        "discovery_only": _load_json(args.discovery_only),
        "fully_supervised": _load_json(args.supervised_pack),
        "discovery_bridge": _load_json(args.discovery_bridge),
        "external_transfer": _load_json(args.external_transfer),
        "stress_matrix": _load_json(args.stress_matrix),
        "mechanism_quality": _load_json(args.mechanism_quality) if args.mechanism_quality else {},
        "efficiency": _load_json(args.efficiency) if args.efficiency else {},
        "seed_summary": _load_json(args.seed_summary) if args.seed_summary else {},
        "statistical_tests": _load_json(args.statistical_tests) if args.statistical_tests else {},
        "subtype_generalization": _load_json(args.subtype_generalization) if args.subtype_generalization else {},
        "component_ablation": _load_json(args.component_ablation) if args.component_ablation else {},
        "schema_budget_sensitivity": _load_json(args.schema_budget_sensitivity) if args.schema_budget_sensitivity else {},
        "strong_decoder_sanity": _load_json(args.strong_decoder_sanity) if args.strong_decoder_sanity else {},
        "fmgbridge_budget_scalability": _load_json(args.fmgbridge_budget_scalability) if args.fmgbridge_budget_scalability else {},
        "paper_display_names": PAPER_NAME_MAP,
    }
    print(f"[INFO] Merged tracks:"
          f"{' mechanism_quality' if args.mechanism_quality else ''}"
          f"{' efficiency' if args.efficiency else ''}"
          f"{' seed_summary' if args.seed_summary else ''}"
          f"{' statistical_tests' if args.statistical_tests else ''}"
          f"{' subtype_generalization' if args.subtype_generalization else ''}"
          f"{' component_ablation' if args.component_ablation else ''}"
          f"{' schema_budget_sensitivity' if args.schema_budget_sensitivity else ''}"
          f"{' strong_decoder_sanity' if args.strong_decoder_sanity else ''}"
          f"{' fmgbridge_budget_scalability' if args.fmgbridge_budget_scalability else ''}")

    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[INFO] Merged evidence written to {out_path}")


if __name__ == "__main__":
    main()
