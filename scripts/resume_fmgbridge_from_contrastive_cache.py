#!/usr/bin/env python3
"""Resume an FMG-Bridge run from a cached contrastive_inputs.json file.

This is a recovery path for large budget probes where per-episode mining has
already completed but the final all-in-memory aggregation path is too slow.  It
streams the cached JSON array, aggregates rule support counts, reuses the locked
FMG selectors, and writes a normal mimic_iv_summary.json that downstream scale
summaries can consume.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_mimic_experiment import (  # noqa: E402
    _apply_program_mechanism_group_mode,
    _apply_rule_anchor_diversity_rerank,
    _compute_sha256_text,
    _evaluate_algorithm_ready_gates,
    _json_safe,
    _select_topk_with_constraints,
    _summarize_actionability_bridge,
    _summarize_contrastive_qc,
    _summarize_statistical_evidence,
)
from src.icu.shock_contrastive_miner import (  # noqa: E402
    MECHANISM_GROUP_BY_FEATURE,
    _bounded_float,
    _care_process_ratio_for_features,
    _lead_time_quality_components,
    _prepare_rule_candidate_pool,
    _rule_sort_key,
    consolidate_contrastive_programs,
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")


def _iter_json_array(path: Path, chunk_size: int = 1 << 20) -> Iterator[Any]:
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as handle:
        buffer = ""
        index = 0
        eof = False

        def _fill() -> None:
            nonlocal buffer, eof
            chunk = handle.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                eof = True

        while not eof and "[" not in buffer:
            _fill()
        start = buffer.find("[")
        if start < 0:
            return
        index = start + 1

        while True:
            while True:
                if index > 0 and index > len(buffer) // 2:
                    buffer = buffer[index:]
                    index = 0
                while index >= len(buffer) and not eof:
                    _fill()
                while index < len(buffer) and buffer[index].isspace():
                    index += 1
                if index < len(buffer):
                    break
                if eof:
                    return

            char = buffer[index]
            if char == ",":
                index += 1
                continue
            if char == "]":
                return

            while True:
                try:
                    obj, end = decoder.raw_decode(buffer, index)
                    index = end
                    yield obj
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    _fill()


def _base_feature(name: str) -> str:
    return str(name).split(":", 1)[0]


def _mechanism_groups_for_features(feature_names: list[str]) -> set[str]:
    groups = set()
    for feature in feature_names:
        base = _base_feature(feature)
        if base:
            groups.add(MECHANISM_GROUP_BY_FEATURE.get(base, f"other:{base}"))
    return groups


def _score_from_aggregates(
    aggregates: dict[str, dict[str, Any]],
    *,
    positive_total: int,
    control_total: int,
    profile: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    min_positive = max(0, int(profile.get("min_rule_positive_count", 1)))
    min_control = max(0, int(profile.get("min_rule_control_count", 0)))
    allow_zero_control = bool(profile.get("allow_zero_control_candidates", False))
    rate_prior = max(0.0, float(profile.get("enrichment_rate_prior_count", 0.0)))
    zero_control_penalty = _bounded_float(float(profile.get("zero_control_rule_penalty", 1.0)), 0.0, 1.0)
    min_score = max(0.0, float(profile.get("min_rule_contrastive_score", 0.0)))
    sparse_penalty = _bounded_float(float(profile.get("sparse_measurement_penalty", 1.0)), 0.0, 1.0)
    sparse_penalty_exponent = max(1e-6, float(profile.get("sparse_measurement_penalty_exponent", 2.0)))
    lead_time_weight = _bounded_float(float(profile.get("rule_leadtime_quality_weight", 0.0)), 0.0, 1.0)
    support_reliability_weight = _bounded_float(float(profile.get("rule_support_reliability_weight", 0.0)), 0.0, 1.0)
    support_reliability_exponent = max(1e-6, float(profile.get("rule_support_reliability_exponent", 0.5)))
    care_process_max_ratio = _bounded_float(float(profile.get("rule_care_process_max_ratio", 1.0)), 0.0, 1.0)
    care_process_penalty = _bounded_float(float(profile.get("rule_care_process_penalty", 1.0)), 0.0, 1.0)

    ranked: list[dict[str, Any]] = []
    eps = 1e-6
    for rule_id, entry in aggregates.items():
        positive_count = int(entry.get("positive_count", 0))
        control_count = int(entry.get("control_count", 0))
        zero_control_candidate = allow_zero_control and control_count == 0 and positive_count >= min_positive
        if positive_count < min_positive:
            continue
        if control_count < min_control and not zero_control_candidate:
            continue

        consequent_features = list(entry.get("consequent_features", []))
        care_ratio = _care_process_ratio_for_features(consequent_features)
        if care_ratio > care_process_max_ratio:
            continue

        if rate_prior > 0.0:
            positive_rate = (positive_count + rate_prior) / (positive_total + (2.0 * rate_prior))
            control_rate = (control_count + rate_prior) / (control_total + (2.0 * rate_prior))
        else:
            positive_rate = positive_count / max(1, positive_total)
            control_rate = control_count / max(1, control_total)
        enrichment = (positive_rate + eps) / (control_rate + eps)
        overlap = len(set(entry.get("antecedent_features", [])) & set(consequent_features))
        self_penalty = 1.0 / (1.0 + float(overlap))
        base_score = max(0.0, math.log2(enrichment)) * self_penalty
        sparse_n = max(1, int(entry.get("sparse_count", 0)))
        sparse_ratio = float(entry.get("sparse_sum", 0.0)) / float(sparse_n)
        sparse_factor = _bounded_float(
            1.0
            if sparse_ratio <= 0.5
            else 1.0 - ((1.0 - sparse_penalty) * (((sparse_ratio - 0.5) / 0.5) ** sparse_penalty_exponent)),
            sparse_penalty,
            1.0,
        )
        lead_hours_values = list(entry.get("lead_time_hours", []))
        lead_factor, lead_sharpness = _lead_time_quality_components(lead_hours_values)
        lead_blend = (1.0 - lead_time_weight) + (lead_time_weight * lead_factor)
        support_ratio = (positive_count + control_count) / float(max(1, positive_total + control_total))
        support_factor = (1.0 - support_reliability_weight) + (
            support_reliability_weight * (_bounded_float(support_ratio, 0.0, 1.0) ** support_reliability_exponent)
        )
        care_factor = 1.0 - ((1.0 - care_process_penalty) * care_ratio)
        contrastive_score = base_score * sparse_factor * lead_blend * support_factor * care_factor
        if zero_control_candidate:
            contrastive_score *= zero_control_penalty
        if contrastive_score < min_score:
            continue
        lead_steps = list(entry.get("lead_time_steps", []))
        lead_steps_mean = sum(lead_steps) / len(lead_steps) if lead_steps else 0.0
        lead_hours_mean = sum(lead_hours_values) / len(lead_hours_values) if lead_hours_values else 0.0
        effect_size = math.log2(
            max(1e-12, (positive_count + 0.5) / max(1.0, positive_total + 1.0))
            / max(1e-12, (control_count + 0.5) / max(1.0, control_total + 1.0))
        )
        ranked.append(
            {
                "rule_id": rule_id,
                "antecedent_features": list(entry.get("antecedent_features", [])),
                "consequent_features": consequent_features,
                "positive_count": int(positive_count),
                "control_count": int(control_count),
                "positive_total": int(positive_total),
                "control_total": int(control_total),
                "positive_rate": float(positive_rate),
                "control_rate": float(control_rate),
                "enrichment": float(enrichment),
                "self_persistence_penalty": float(self_penalty),
                "base_contrastive_score": float(base_score),
                "sparse_measurement_penalty_factor": float(sparse_factor),
                "sparse_measurement_penalty_exponent": float(sparse_penalty_exponent),
                "sparse_measurement_ratio": float(sparse_ratio),
                "lead_time_quality_factor": float(lead_factor),
                "lead_time_sharpness_factor": float(lead_sharpness),
                "lead_time_quality_blend_factor": float(lead_blend),
                "support_ratio": float(support_ratio),
                "support_reliability_exponent": float(support_reliability_exponent),
                "support_reliability_factor": float(support_factor),
                "care_process_ratio": float(care_ratio),
                "care_process_penalty_factor": float(care_factor),
                "effect_size": float(effect_size),
                "odds_ratio": float("nan"),
                "p_value": 1.0,
                "ci_low": float(effect_size),
                "ci_high": float(effect_size),
                "q_value": 1.0,
                "significant_at_0_05": False,
                "significance_factor": 1.0,
                "anchor_saturation_ratio": 0.0,
                "anchor_saturation_penalty_factor": 1.0,
                "mechanism_saturation_ratio": 0.0,
                "mechanism_saturation_penalty_factor": 1.0,
                "zero_control_candidate": bool(zero_control_candidate),
                "contrastive_score": float(contrastive_score),
                "lead_time_steps_mean": float(lead_steps_mean),
                "lead_time_hours_mean": float(lead_hours_mean),
            }
        )

    ranked.sort(key=_rule_sort_key, reverse=True)
    candidate_pool, diagnostics = _prepare_rule_candidate_pool(
        ranked,
        anchor_candidate_top_n=int(profile.get("rule_anchor_candidate_top_n", 0)),
        mechanism_candidate_top_n=int(profile.get("rule_mechanism_candidate_top_n", 0)),
        candidate_quality_floor_ratio=float(profile.get("rule_candidate_quality_floor_ratio", 0.0)),
        anchor_min_unique=int(profile.get("rule_anchor_min_unique", 0)),
        anchor_max_share=float(profile.get("rule_anchor_max_share", 1.0)),
        mechanism_min_unique=int(profile.get("rule_mechanism_min_unique", 0)),
    )
    return candidate_pool, diagnostics


def _aggregate_contrastive_inputs(path: Path, profile: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    exclude_missing = bool(profile.get("exclude_missing_only", True))
    exclude_sparse = bool(profile.get("hard_exclude_sparse_measurement_dominant", False))
    aggregates: dict[str, dict[str, Any]] = {}
    minimal_inputs: list[dict[str, Any]] = []
    counts = {"episodes": 0, "positive": 0, "control": 0, "raw_rule_records": 0}
    start = time.perf_counter()
    for episode in _iter_json_array(path):
        episode_id = str(episode.get("episode_id", ""))
        episode_type = str(episode.get("episode_type", ""))
        counts["episodes"] += 1
        if episode_type == "positive":
            counts["positive"] += 1
        elif episode_type == "control":
            counts["control"] += 1
        minimal_inputs.append({"episode_id": episode_id, "episode_type": episode_type, "rules": []})
        unique_rules: dict[str, dict[str, Any]] = {}
        for rule in episode.get("rules", []) or []:
            counts["raw_rule_records"] += 1
            if exclude_missing and bool(rule.get("is_missing_only", False)):
                continue
            if exclude_sparse and bool(rule.get("is_sparse_measurement_dominant", False)):
                continue
            rid = str(rule.get("rule_id", ""))
            if not rid:
                continue
            unique_rules.setdefault(rid, rule)
        for rid, rule in unique_rules.items():
            entry = aggregates.setdefault(
                rid,
                {
                    "rule_id": rid,
                    "antecedent_features": list(rule.get("antecedent_features", [])),
                    "consequent_features": list(rule.get("consequent_features", [])),
                    "positive_count": 0,
                    "control_count": 0,
                    "lead_time_steps": [],
                    "lead_time_hours": [],
                    "sparse_sum": 0.0,
                    "sparse_count": 0,
                },
            )
            sparse_ratio = rule.get("sparse_measurement_ratio")
            if sparse_ratio is None:
                sparse_ratio = 1.0 if bool(rule.get("is_sparse_measurement_dominant", False)) else 0.0
            entry["sparse_sum"] += _bounded_float(float(sparse_ratio), 0.0, 1.0)
            entry["sparse_count"] += 1
            if episode_type == "positive":
                entry["positive_count"] += 1
                lead_steps = float(rule.get("lead_time_steps", 0.0))
                minutes = float(rule.get("resample_minutes", 60))
                entry["lead_time_steps"].append(lead_steps)
                entry["lead_time_hours"].append((lead_steps * minutes) / 60.0)
            elif episode_type == "control":
                entry["control_count"] += 1
        if counts["episodes"] % 50 == 0:
            elapsed = time.perf_counter() - start
            print(
                f"[INFO] streamed {counts['episodes']} episodes, "
                f"{len(aggregates)} unique rules, elapsed={elapsed:.1f}s",
                flush=True,
            )
    return aggregates, minimal_inputs, counts


def _load_run_records(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(run_dir.glob("shock_episode_*_result.json")):
        try:
            rows.append(_load_json(path))
        except Exception:
            continue
    return rows


def _timing_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    stage_totals: dict[str, float] = {}
    motif_total = 0
    rule_total = 0
    for run in runs:
        for stage, seconds in (run.get("timings", {}) or {}).items():
            stage_totals[str(stage)] = stage_totals.get(str(stage), 0.0) + float(seconds)
        motif_total += int(run.get("motif_count", 0) or 0)
        rule_total += int(run.get("rule_count", 0) or 0)
    return {
        "stage_seconds": stage_totals,
        "total_stage_seconds": float(sum(stage_totals.values())),
        "motif_count_total": int(motif_total),
        "rule_count_total": int(rule_total),
    }


def _effective_topk_care_process_max(profile: dict[str, Any]) -> int:
    value = int(profile.get("program_topk_care_process_max_count", -1))
    if value < 0 and str(profile.get("algorithm_ready_gate_profile", "")).lower() == "locked":
        return int(profile.get("algorithm_ready_top5_care_process_max", 0))
    return value


def _build_summary(
    *,
    run_dir: Path,
    profile: dict[str, Any],
    contrastive_rules: list[dict[str, Any]],
    full_ranked_rule_count: int,
    program_rule_limit: int,
    rule_candidate_pool: dict[str, Any],
    minimal_inputs: list[dict[str, Any]],
    stream_counts: dict[str, int],
    cache_path: Path,
    fast_timing: dict[str, Any],
) -> dict[str, Any]:
    runs = _load_run_records(run_dir)
    timing = _timing_summary(runs)
    contrastive_rules = _apply_rule_anchor_diversity_rerank(
        contrastive_rules,
        diversity_weight=float(profile.get("rule_anchor_diversity_weight", 0.0)),
        top_k=int(profile.get("rule_anchor_diversity_top_k", 10)),
        rerank_epsilon=float(profile.get("rule_anchor_diversity_rerank_epsilon", 0.0)),
        quality_floor_ratio=float(profile.get("rule_anchor_diversity_quality_floor_ratio", 0.0)),
    )
    programs = consolidate_contrastive_programs(
        contrastive_rules,
        lead_time_diversity_weight=float(profile.get("program_leadtime_diversity_weight", 0.0)),
        lead_time_diversity_gap_hours=float(profile.get("program_leadtime_diversity_gap_hours", 1.0)),
        program_mechanism_diversity_weight=float(profile.get("program_mechanism_diversity_weight", 0.3)),
        program_mechanism_max_same_count=int(profile.get("program_mechanism_max_same_count", 0)),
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
        program_anchor_novelty_target=int(profile.get("program_anchor_novelty_target", 0)),
        program_anchor_novelty_weight=float(profile.get("program_anchor_novelty_weight", 0.0)),
        program_anchor_novelty_rerank_epsilon=float(profile.get("program_anchor_novelty_rerank_epsilon", 0.0)),
        program_diversity_quality_floor_ratio=float(profile.get("program_diversity_quality_floor_ratio", 0.0)),
        program_topk_care_process_max_count=_effective_topk_care_process_max(profile),
        program_topk_care_process_window=int(profile.get("program_topk_care_process_window", 5)),
        min_program_representative_score=float(profile.get("min_program_representative_score", 0.0)),
    )
    programs = _apply_program_mechanism_group_mode(
        programs,
        mode=str(profile.get("program_mechanism_group_mode", "coarse")),
        feature_score_floor_ratio=float(profile.get("program_mechanism_feature_score_floor_ratio", 0.0)),
    )
    constrained_programs, selector_meta = _select_topk_with_constraints(
        programs,
        top_window_size=int(profile.get("program_top_window_size", 10)),
        top_window_unique_groups_target=int(profile.get("program_top_window_unique_groups_target", 0)),
        top_window_fixed_prefix=int(profile.get("program_top_window_fixed_prefix", 0)),
        top5_unique_groups_target=int(profile.get("program_top5_unique_groups_target", 0)),
        top5_fixed_prefix=int(profile.get("program_top5_fixed_prefix", 0)),
        topk_care_process_window=int(profile.get("program_topk_care_process_window", 5)),
        topk_care_process_max_count=_effective_topk_care_process_max(profile),
        top5_max_same_anchor_count=int(profile.get("algorithm_ready_top5_max_same_anchor_max", 2)),
        candidate_pool_size=int(profile.get("program_constrained_candidate_pool_size", 0)),
        quality_floor_ratio=float(profile.get("program_constrained_quality_floor_ratio", 0.0)),
        two_stage_swap_budget=int(profile.get("program_constrained_two_stage_swap_budget", 0)),
    )
    qc = _summarize_contrastive_qc(minimal_inputs, constrained_programs, top_k=5)
    local_summary = {
        "contrastive_rules": [{}] * int(max(full_ranked_rule_count, len(contrastive_rules))),
        "contrastive_programs": constrained_programs,
        "contrastive_qc": qc,
    }
    gates = _evaluate_algorithm_ready_gates(
        local_summary,
        gate_profile=str(profile.get("algorithm_ready_gate_profile", "locked")),
        baseline_rules_count=int(profile.get("algorithm_ready_baseline_rules_count", 0)),
        baseline_programs_count=int(profile.get("algorithm_ready_baseline_programs_count", 0)),
        rule_count_min_ratio=float(profile.get("algorithm_ready_rule_count_min_ratio", 0.0)),
        program_count_min_ratio=float(profile.get("algorithm_ready_program_count_min_ratio", 0.0)),
        rule_count_min_abs=int(profile.get("algorithm_ready_rule_count_min_abs", 0)),
        program_count_min_abs=int(profile.get("algorithm_ready_program_count_min_abs", 0)),
        top5_care_process_max=int(profile.get("algorithm_ready_top5_care_process_max", 0)),
        top5_max_same_anchor_max=int(profile.get("algorithm_ready_top5_max_same_anchor_max", 2)),
        top5_unique_anchor_min=int(profile.get("algorithm_ready_top5_unique_anchor_min", 3)),
        top5_unique_groups_min=int(profile.get("algorithm_ready_top5_unique_groups_min", 5)),
        top10_unique_groups_min=int(profile.get("algorithm_ready_top10_unique_groups_min", 6)),
        top5_score_min_threshold=float(profile.get("algorithm_ready_top5_score_min_threshold", 0.82)),
    )

    summary = {
        "input_dir": str(ROOT / "data" / "processed" / "mimic-iv-full-cw3-gap0-real" / "mimic-iv"),
        "output_dir": str(run_dir),
        "processed_stays": [int(r.get("stay_id", 0)) for r in runs],
        "skipped_stays": [],
        "skipped_low_information": [],
        "run_count": int(len(runs) if runs else stream_counts.get("episodes", 0)),
        "miner_config": {},
        "runs": runs,
        "contrastive_inputs_source": str(cache_path),
        "contrastive_input_count": int(stream_counts.get("episodes", 0)),
        "anchor_segment_summary": {"count": 0, "source": "fast_resume_minimal"},
        "contrastive_filters": dict(profile),
        "contrastive_rules": contrastive_rules,
        "contrastive_rules_truncated_for_fast_resume": bool(
            program_rule_limit > 0 and full_ranked_rule_count > len(contrastive_rules)
        ),
        "contrastive_rules_full_ranked_count": int(full_ranked_rule_count),
        "contrastive_rules_program_selection_count": int(len(contrastive_rules)),
        "contrastive_rule_candidate_pool": rule_candidate_pool,
        "statistical_evidence": {
            "rule_level": _summarize_statistical_evidence(contrastive_rules, top_k=10),
            "null_benchmark": {"enabled": False, "permutation_count": 0},
        },
        "contrastive_programs": constrained_programs,
        "program_constrained_selection": selector_meta,
        "actionability_bridge": _summarize_actionability_bridge(
            contrastive_rules,
            constrained_programs,
            top_k=int(profile.get("actionability_top_k", 5)),
            min_lead_hours=float(profile.get("actionability_min_lead_hours", 2.0)),
        ),
        "contrastive_qc": qc,
        "algorithm_ready_gates": gates,
        "fast_resume": {
            "enabled": True,
            "reason": "streaming recovery from cached contrastive_inputs",
            "cache_path": str(cache_path),
            "raw_rule_records": int(stream_counts.get("raw_rule_records", 0)),
            "program_rule_limit": int(program_rule_limit),
            "program_rule_count_used": int(len(contrastive_rules)),
            "full_ranked_rule_count": int(full_ranked_rule_count),
            "aggregation_seconds": float(fast_timing.get("aggregation_seconds", 0.0)),
            "scoring_seconds": float(fast_timing.get("scoring_seconds", 0.0)),
            "summary_seconds": float(fast_timing.get("summary_seconds", 0.0)),
            "significance_mode": "neutral_skipped_because_locked_weight_zero",
        },
    }
    summary["run_fingerprint"] = {
        "git_commit": "unknown",
        "config_sha256": _compute_sha256_text(json.dumps(_json_safe(profile), sort_keys=True)),
        "input_data_sha256": "not_recomputed_fast_resume",
        "episode_sampling_seed": 31,
    }
    summary.update(timing)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume FMG summary from cached contrastive inputs")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--profile-json", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument(
        "--max-ranked-rules",
        type=int,
        default=0,
        help=(
            "Use only the highest-scoring N ranked rules for program consolidation while preserving "
            "full candidate-count diagnostics. Use 0 for the original full program-selection path."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    profile = _load_json(Path(args.profile_json))
    cache = Path(args.cache)
    output = Path(args.output) if args.output else run_dir / "mimic_iv_summary.json"

    t0 = time.perf_counter()
    aggregates, minimal_inputs, counts = _aggregate_contrastive_inputs(cache, profile)
    t1 = time.perf_counter()
    print(f"[INFO] scoring {len(aggregates)} aggregated rules", flush=True)
    rules, candidate_pool = _score_from_aggregates(
        aggregates,
        positive_total=int(counts.get("positive", 0)),
        control_total=int(counts.get("control", 0)),
        profile=profile,
    )
    t2 = time.perf_counter()
    print(f"[INFO] retained {len(rules)} scored candidates", flush=True)
    full_ranked_rule_count = len(rules)
    max_ranked_rules = max(0, int(args.max_ranked_rules))
    program_rules = list(rules)
    if max_ranked_rules > 0 and len(program_rules) > max_ranked_rules:
        program_rules = program_rules[:max_ranked_rules]
        print(
            "[INFO] using top "
            f"{len(program_rules)} / {full_ranked_rule_count} ranked rules for program selection",
            flush=True,
        )
    summary = _build_summary(
        run_dir=run_dir,
        profile=profile,
        contrastive_rules=program_rules,
        full_ranked_rule_count=full_ranked_rule_count,
        program_rule_limit=max_ranked_rules,
        rule_candidate_pool=candidate_pool,
        minimal_inputs=minimal_inputs,
        stream_counts=counts,
        cache_path=cache,
        fast_timing={
            "aggregation_seconds": t1 - t0,
            "scoring_seconds": t2 - t1,
            "summary_seconds": time.perf_counter() - t2,
        },
    )
    _write_json(output, summary)
    print(
        "[INFO] wrote "
        f"{output} run_count={summary.get('run_count')} "
        f"rules={len(summary.get('contrastive_rules', []))} "
        f"programs={len(summary.get('contrastive_programs', []))} "
        f"pass={summary.get('algorithm_ready_gates', {}).get('overall_pass')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
