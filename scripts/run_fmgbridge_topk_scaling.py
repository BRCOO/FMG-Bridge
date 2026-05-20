#!/usr/bin/env python3
"""Run top-K selection scaling on a cached FMG-Bridge candidate pool.

The mining step is intentionally reused from an existing FMG-Bridge run.  This
isolates the systems question "what happens as the fixed program budget K
changes?" from the more expensive question "how large can cohort mining get?".
The output is artifact-backed for selection quality, redundancy, dimensionality,
and selector runtime.  Bridge AUPRC is not recomputed here because the cached
MIMIC summary does not store per-episode firing matrices for selected programs.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_component_ablation_upgrade import build_reference_profile  # noqa: E402
from scripts.run_mimic_experiment import (  # noqa: E402
    _apply_program_mechanism_group_mode,
    _select_topk_with_constraints,
)
from src.icu.shock_contrastive_miner import consolidate_contrastive_programs  # noqa: E402


DEFAULT_SOURCE_SUMMARY = (
    ROOT
    / "artifacts"
    / "results"
    / "mimic_iv"
    / "fmgbridge_budget_scalability_v1"
    / "budget_80"
    / "mimic_iv_summary.json"
)
DEFAULT_OUT_DIR = ROOT / "artifacts" / "results" / "mimic_iv" / "fmgbridge_topk_scaling_v1"


def _parse_csv_ints(value: str) -> list[int]:
    return [int(v.strip()) for v in str(value).split(",") if v.strip()]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8")


def _safe_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return parsed


def _feature_base(name: str) -> str:
    return str(name).split(":", 1)[0]


def _program_groups(program: dict[str, Any]) -> set[str]:
    return {str(group) for group in program.get("mechanism_groups", []) or [] if str(group)}


def _program_anchor(program: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted(_feature_base(f) for f in program.get("antecedent_features", []) or [] if str(f)))


def _program_signature(program: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    antecedent = tuple(sorted(_feature_base(f) for f in program.get("antecedent_features", []) or [] if str(f)))
    consequent = tuple(sorted(_feature_base(f) for f in program.get("consequent_features", []) or [] if str(f)))
    return antecedent, consequent


def _redundancy_ratio(programs: list[dict[str, Any]]) -> float:
    if not programs:
        return float("nan")
    counts: dict[tuple[tuple[str, ...], tuple[str, ...]], int] = {}
    for program in programs:
        signature = _program_signature(program)
        counts[signature] = counts.get(signature, 0) + 1
    duplicate_count = sum(count - 1 for count in counts.values() if count > 1)
    return float(duplicate_count / max(1, len(programs)))


def _jaccard_redundancy(programs: list[dict[str, Any]]) -> float:
    if len(programs) <= 1:
        return 0.0
    sims: list[float] = []
    token_sets: list[set[str]] = []
    for program in programs:
        tokens = {f"anchor:{name}" for name in _program_anchor(program)}
        tokens.update({f"group:{group}" for group in _program_groups(program)})
        token_sets.append(tokens)
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = token_sets[i].union(token_sets[j])
            if not union:
                continue
            sims.append(len(token_sets[i].intersection(token_sets[j])) / float(len(union)))
    return float(np.mean(sims)) if sims else 0.0


def _care_process_count(programs: list[dict[str, Any]]) -> int:
    return int(sum(1 for program in programs if "care_process" in _program_groups(program)))


def _score_summary(programs: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [_safe_float(program.get("representative_score")) for program in programs]
    scores = [v for v in scores if math.isfinite(v)]
    if not scores:
        return {"count": 0}
    return {
        "count": len(scores),
        "min": float(min(scores)),
        "mean": float(np.mean(scores)),
        "max": float(max(scores)),
    }


def _positive_support_density(programs: list[dict[str, Any]]) -> float:
    values: list[float] = []
    for program in programs:
        support = dict(program.get("representative_score_support", {}) or {})
        pos_total = int(support.get("positive_total", 0) or 0)
        pos_count = int(support.get("positive_count", 0) or 0)
        if pos_total > 0:
            values.append(pos_count / float(pos_total))
    return float(np.mean(values)) if values else float("nan")


def _select_for_k(
    *,
    rules: list[dict[str, Any]],
    profile: dict[str, Any],
    k: int,
) -> dict[str, Any]:
    program_start = time.perf_counter()
    programs = consolidate_contrastive_programs(
        rules,
        max_programs=max(int(k), int(profile.get("program_preselect_coverage_window", 20)), 20),
        lead_time_diversity_weight=float(profile.get("program_leadtime_diversity_weight", 0.0)),
        lead_time_diversity_gap_hours=float(profile.get("program_leadtime_diversity_gap_hours", 1.0)),
        program_mechanism_diversity_weight=float(profile.get("program_mechanism_diversity_weight", 0.3)),
        program_care_process_penalty=float(profile.get("program_care_process_penalty", 0.1)),
        program_redundancy_penalty_weight=float(profile.get("program_redundancy_penalty_weight", 0.0)),
        program_coverage_target=int(profile.get("program_coverage_target", 0)),
        program_coverage_target_weight=float(profile.get("program_coverage_target_weight", 0.0)),
        program_anchor_diversity_weight=float(profile.get("program_anchor_diversity_weight", 0.0)),
        program_anchor_candidate_top_n=int(profile.get("program_anchor_candidate_top_n", 0)),
        program_anchor_candidate_quality_ratio=float(profile.get("program_anchor_candidate_quality_ratio", 0.0)),
        program_mechanism_candidate_top_n=int(profile.get("program_mechanism_candidate_top_n", 0)),
        program_mechanism_min_unique=int(profile.get("program_mechanism_min_unique", 0)),
        program_anchor_max_same_count=int(profile.get("program_anchor_max_same_count", 0)),
        program_mechanism_max_same_count=int(profile.get("program_mechanism_max_same_count", 0)),
        program_anchor_novelty_target=int(profile.get("program_anchor_novelty_target", 0)),
        program_anchor_novelty_weight=float(profile.get("program_anchor_novelty_weight", 0.0)),
        program_anchor_novelty_rerank_epsilon=float(profile.get("program_anchor_novelty_rerank_epsilon", 0.0)),
        program_diversity_quality_floor_ratio=float(profile.get("program_diversity_quality_floor_ratio", 0.0)),
        program_topk_care_process_max_count=int(profile.get("program_topk_care_process_max_count_effective", profile.get("program_topk_care_process_max_count", -1))),
        program_topk_care_process_window=max(1, min(int(k), int(profile.get("program_topk_care_process_window", 5)))),
        min_program_representative_score=float(profile.get("min_program_representative_score", 0.0)),
    )
    programs = _apply_program_mechanism_group_mode(
        programs,
        mode=str(profile.get("program_mechanism_group_mode", "coarse_plus_feature")),
        feature_score_floor_ratio=float(profile.get("program_mechanism_feature_score_floor_ratio", 0.0)),
    )
    program_seconds = time.perf_counter() - program_start

    selector_start = time.perf_counter()
    selected, selector_meta = _select_topk_with_constraints(
        programs,
        top_window_size=max(1, int(k)),
        top_window_unique_groups_target=min(int(k), max(0, int(profile.get("program_top_window_unique_groups_target", 0)))),
        top_window_fixed_prefix=min(int(k), int(profile.get("program_top_window_fixed_prefix", 0))),
        top5_unique_groups_target=min(5, max(0, int(profile.get("program_top5_unique_groups_target", 0)))),
        top5_fixed_prefix=min(5, int(profile.get("program_top5_fixed_prefix", 0))),
        topk_care_process_window=max(1, min(int(k), int(profile.get("program_topk_care_process_window", 5)))),
        topk_care_process_max_count=int(profile.get("program_topk_care_process_max_count_effective", profile.get("program_topk_care_process_max_count", -1))),
        top5_max_same_anchor_count=int(profile.get("algorithm_ready_top5_max_same_anchor_max", profile.get("program_anchor_max_same_count", 2))),
        candidate_pool_size=max(int(k), int(profile.get("program_constrained_candidate_pool_size", 0))),
        quality_floor_ratio=float(profile.get("program_constrained_quality_floor_ratio", 0.0)),
        two_stage_swap_budget=int(profile.get("program_constrained_two_stage_swap_budget", 0)),
    )
    selector_seconds = time.perf_counter() - selector_start
    selected = selected[: max(1, int(k))]

    top5 = selected[:5]
    covered_groups = {group for program in selected for group in _program_groups(program)}
    top5_groups = {group for program in top5 for group in _program_groups(program)}
    anchor_signatures = {_program_anchor(program) for program in selected}
    bridge_dim = len(selected)
    firing_density_proxy = _positive_support_density(selected)
    return {
        "K": int(k),
        "candidate_program_count": int(len(programs)),
        "selected_program_count": int(len(selected)),
        "bridge_dimension": int(bridge_dim),
        "firing_sparsity_proxy": (
            float(1.0 - firing_density_proxy) if math.isfinite(firing_density_proxy) else float("nan")
        ),
        "mean_positive_support_density": firing_density_proxy,
        "program_coverage": int(len(covered_groups)),
        "top5_program_coverage": int(len(top5_groups)),
        "unique_anchor_count": int(len(anchor_signatures)),
        "redundancy_ratio": _redundancy_ratio(selected),
        "mean_pairwise_jaccard_redundancy": _jaccard_redundancy(selected),
        "care_process_count": _care_process_count(selected),
        "care_process_ratio": float(_care_process_count(selected) / max(1, len(selected))),
        "score": _score_summary(selected),
        "program_build_seconds": float(program_seconds),
        "selector_seconds": float(selector_seconds),
        "runtime_seconds": float(program_seconds + selector_seconds),
        "selector": selector_meta,
        "bridge_auprc": None,
        "bridge_auprc_status": "not_recomputed_no_cached_episode_firings",
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    ordered = sorted(rows, key=lambda row: int(row["K"]))
    return {
        "K_values": [int(row["K"]) for row in ordered],
        "coverage_min": int(min(int(row["program_coverage"]) for row in ordered)),
        "coverage_max": int(max(int(row["program_coverage"]) for row in ordered)),
        "redundancy_ratio_max": float(max(_safe_float(row["redundancy_ratio"]) for row in ordered)),
        "jaccard_redundancy_max": float(max(_safe_float(row["mean_pairwise_jaccard_redundancy"]) for row in ordered)),
        "runtime_seconds_max": float(max(_safe_float(row["runtime_seconds"]) for row in ordered)),
        "bridge_dimension_max": int(max(int(row["bridge_dimension"]) for row in ordered)),
        "interpretation": (
            "Top-K scaling is computed from a cached FMG-Bridge candidate pool. "
            "It measures selection/runtime behavior; bridge AUPRC requires cached per-episode firings."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FMG-Bridge top-K scaling from cached candidate rules")
    parser.add_argument("--source-summary", default=str(DEFAULT_SOURCE_SUMMARY))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--ks", default="5,10,20,50,100")
    parser.add_argument("--keep-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_summary = Path(args.source_summary)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.keep_existing:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = _load_json(source_summary)
    rules = list(data.get("contrastive_rules", []) or [])
    if not rules:
        raise ValueError(f"no contrastive_rules found in {source_summary}")
    ks = sorted(set(_parse_csv_ints(args.ks)))
    if not ks:
        raise ValueError("at least one K is required")

    profile = build_reference_profile()
    source_filters = dict(data.get("contrastive_filters", {}) or {})
    profile.update(source_filters)

    rows = []
    for k in ks:
        row = _select_for_k(rules=rules, profile=profile, k=int(k))
        rows.append(row)
        print(
            "[INFO] "
            f"K={k} selected={row['selected_program_count']} "
            f"coverage={row['program_coverage']} "
            f"red={row['redundancy_ratio']:.3f} "
            f"sparsity_proxy={row['firing_sparsity_proxy']:.3f} "
            f"runtime_s={row['runtime_seconds']:.4f}"
        )

    result = {
        "contract": {
            "audit_name": out_dir.name,
            "source_summary": str(source_summary),
            "source_run_count": int(data.get("run_count", 0) or 0),
            "source_rule_count": int(len(rules)),
            "K_values": ks,
            "status": "topk_selection_scaling_no_bridge_refit",
        },
        "rows": rows,
        "summary": _summarize(rows),
    }
    out_path = out_dir / "fmgbridge_topk_scaling_summary.json"
    _write_json(out_path, result)
    print(f"[INFO] wrote {out_path}")


if __name__ == "__main__":
    main()
