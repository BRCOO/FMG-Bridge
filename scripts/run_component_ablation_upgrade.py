#!/usr/bin/env python3
"""Run component-level FMG-Bridge ablations under the current locked profile."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STRICT_PROFILE_PATH = ROOT / "docs/experiments/strict_profile_icde_locked.json"
DEFAULT_INPUT = ROOT / "data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv"
DEFAULT_OUT_DIR = ROOT / "artifacts/results/mimic_iv/component_ablation_v1"
DEFAULT_BRIDGE_SUMMARY = ROOT / "artifacts/results/mimic_iv/comparator_bridge_v4/comparator_bridge_summary.json"
DEFAULT_SUPERVISED_SUMMARY = ROOT / "artifacts/results/mimic_iv/comparator_supervised_v3/comparator_summary.json"

FORMAL_LOCKED_OVERRIDES: dict[str, Any] = {
    "min_episode_timesteps": 1,
    "min_rule_positive_count": 2,
    "min_rule_control_count": 1,
    "enrichment_rate_prior_count": 0.0,
    "zero_control_rule_penalty": 1.0,
    "sparse_measurement_penalty": 0.55,
    "sparse_measurement_penalty_exponent": 2.0,
    "rule_anchor_saturation_penalty_weight": 0.0,
    "rule_anchor_saturation_penalty_exponent": 1.0,
    "rule_anchor_diversity_weight": 0.65,
    "rule_anchor_diversity_top_k": 5,
    "rule_anchor_diversity_rerank_epsilon": 0.15,
    "rule_anchor_diversity_quality_floor_ratio": 0.9,
    "rule_mechanism_diversity_weight": 0.0,
    "rule_mechanism_diversity_top_k": 10,
    "rule_mechanism_diversity_rerank_epsilon": 0.1,
    "rule_mechanism_diversity_quality_floor_ratio": 0.9,
    "rule_mechanism_diversity_target": 0,
    "rule_leadtime_quality_weight": 0.0,
    "rule_support_reliability_weight": 0.0,
    "rule_consensus_boost_weight": 0.0,
    "rule_significance_weight": 0.0,
    "rule_significance_max_q_value": 1.0,
    "program_leadtime_diversity_weight": 0.0,
    "program_leadtime_diversity_gap_hours": 1.0,
    "program_mechanism_diversity_weight": 0.3,
    "program_care_process_penalty": 0.1,
    "program_redundancy_penalty_weight": 0.0,
    "program_coverage_target": 0,
    "program_coverage_target_weight": 0.0,
    "program_anchor_diversity_weight": 0.8,
    "program_anchor_candidate_top_n": 25,
    "program_anchor_candidate_quality_ratio": 0.8,
    "program_mechanism_candidate_top_n": 3,
    "program_mechanism_min_unique": 7,
    "program_mechanism_group_mode": "coarse_plus_feature",
    "program_mechanism_feature_score_floor_ratio": 0.85,
    "program_score_calibration_mode": "none",
    "program_score_calibration_quantile_low": 0.5,
    "program_score_calibration_quantile_high": 0.9,
    "program_score_calibration_target_low": 0.0,
    "program_score_calibration_target_high": 0.0,
    "program_score_calibration_blend_weight": 1.0,
    "program_support_confidence_weight": 0.0,
    "program_support_confidence_z_score": 1.96,
    "program_support_confidence_floor": 0.6,
    "program_support_confidence_exponent": 1.0,
    "program_anchor_max_same_count": 2,
    "program_anchor_novelty_target": 3,
    "program_anchor_novelty_weight": 0.6,
    "program_anchor_novelty_rerank_epsilon": 0.15,
    "program_diversity_quality_floor_ratio": 0.9,
    "program_top_window_unique_groups_target": 7,
    "program_top_window_size": 10,
    "program_top_window_fixed_prefix": 0,
    "program_top5_unique_groups_target": 5,
    "program_top5_fixed_prefix": 0,
    "program_constrained_candidate_pool_size": 20,
    "program_constrained_quality_floor_ratio": 0.85,
    "program_constrained_two_stage_swap_budget": 25,
    "program_constraint_autotune_steps": 2,
    "program_constraint_autotune_group_step": 1,
    "program_constraint_autotune_pool_step": 5,
    "program_preselect_coverage_min_unique_groups": 7,
    "program_preselect_coverage_window": 20,
    "program_preselect_quality_floor_ratio": 0.8,
    "program_topk_care_process_max_count": 0,
    "program_topk_care_process_window": 5,
    "min_program_representative_score": 0.0,
    "shadow_predictive_blend_weight": 0.0,
    "shadow_predictive_max_adjustment": 0.03,
    "shadow_predictive_quality_floor_ratio": 0.9,
    "algorithm_ready_gate_profile": "locked",
    "algorithm_ready_top5_care_process_max": 0,
    "algorithm_ready_top5_max_same_anchor_max": 2,
    "algorithm_ready_top5_unique_anchor_min": 3,
    "algorithm_ready_top5_unique_groups_min": 5,
    "algorithm_ready_top10_unique_groups_min": 6,
    "algorithm_ready_top5_score_min_threshold": 0.82,
}

TRANSFER_TOLERANCES: dict[str, Any] = {
    "transfer_max_drop_top5_unique_groups": 1,
    "transfer_max_drop_top10_unique_groups": 2,
    "transfer_max_drop_top5_score_min": 0.4,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run component-level locked-profile ablations")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--bridge-summary", default=str(DEFAULT_BRIDGE_SUMMARY))
    parser.add_argument("--supervised-summary", default=str(DEFAULT_SUPERVISED_SUMMARY))
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_reference_profile() -> dict[str, Any]:
    profile = dict(_load_json(STRICT_PROFILE_PATH))
    profile.update(FORMAL_LOCKED_OVERRIDES)
    profile["transfer_baseline_top5_unique_groups"] = -1
    profile["transfer_baseline_top10_unique_groups"] = -1
    profile["transfer_baseline_top5_score_min"] = float("nan")
    profile.update(TRANSFER_TOLERANCES)
    return profile


def build_variant_profiles(baseline_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    base = build_reference_profile()
    transfer_enabled = dict(base)
    transfer_enabled.update(
        {
            "transfer_baseline_top5_unique_groups": int(baseline_metrics["top5_unique_groups"]),
            "transfer_baseline_top10_unique_groups": int(baseline_metrics["top10_unique_groups"]),
            "transfer_baseline_top5_score_min": float(baseline_metrics["top5_score_min"]),
        }
    )
    variants = [
        {
            "name": "reference_locked_full",
            "variant_kind": "reference",
            "description": "Formal locked profile with structural controls, feature-level grouping, and active transfer target.",
            "profile": transfer_enabled,
        },
        {
            "name": "ablate_transfer_aware_term",
            "variant_kind": "core_ablation",
            "description": "Disable the transfer-aware target while keeping the rest of the locked profile fixed.",
            "profile": base,
        },
        {
            "name": "ablate_diversity_control",
            "variant_kind": "core_ablation",
            "description": "Remove anchor/mechanism diversity shaping and top-window coverage repair.",
            "profile": {
                **transfer_enabled,
                "rule_anchor_diversity_weight": 0.0,
                "rule_anchor_diversity_top_k": 0,
                "rule_anchor_diversity_rerank_epsilon": 0.0,
                "rule_anchor_diversity_quality_floor_ratio": 0.0,
                "program_mechanism_diversity_weight": 0.0,
                "program_anchor_diversity_weight": 0.0,
                "program_anchor_novelty_weight": 0.0,
                "program_diversity_quality_floor_ratio": 0.0,
                "program_mechanism_min_unique": 0,
                "program_top_window_unique_groups_target": 0,
                "program_top5_unique_groups_target": 0,
                "program_preselect_coverage_min_unique_groups": 0,
            },
        },
        {
            "name": "ablate_feature_grouping",
            "variant_kind": "core_ablation",
            "description": "Collapse the feature-level mechanism expansion back to coarse grouping only.",
            "profile": {
                **transfer_enabled,
                "program_mechanism_group_mode": "coarse",
                "program_mechanism_feature_score_floor_ratio": 0.0,
            },
        },
        {
            "name": "probe_significance_weighting",
            "variant_kind": "augmentation_probe",
            "description": "Activate statistical evidence weighting to test whether it deserves a core claim.",
            "profile": {
                **transfer_enabled,
                "rule_significance_weight": 0.2,
                "rule_significance_max_q_value": 1.0,
            },
        },
        {
            "name": "probe_leadtime_terms",
            "variant_kind": "augmentation_probe",
            "description": "Activate rule/program lead-time weighting to test whether it materially strengthens the locked slice.",
            "profile": {
                **transfer_enabled,
                "rule_leadtime_quality_weight": 0.25,
                "program_leadtime_diversity_weight": 0.25,
            },
        },
    ]
    return variants


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed):
        return None
    return parsed


def _failure_reasons(gates: dict[str, Any]) -> list[str]:
    failure_attr = dict(gates.get("failure_attribution", {}) or {})
    quality_failures = [str(x) for x in failure_attr.get("quality_failures", []) or [] if str(x)]
    if quality_failures:
        return quality_failures
    reason = str(failure_attr.get("reason", "") or "").strip()
    if reason:
        return [reason]
    return []


def summarize_run(
    *,
    name: str,
    variant_kind: str,
    description: str,
    summary: dict[str, Any],
    run_dir: Path,
    profile_path: Path,
) -> dict[str, Any]:
    qc = dict(summary.get("contrastive_qc", {}) or {})
    diversity = dict(qc.get("mechanism_diversity", {}) or {})
    gates = dict(summary.get("algorithm_ready_gates", {}) or {})
    filters = dict(summary.get("contrastive_filters", {}) or {})
    row = {
        "name": name,
        "variant_kind": variant_kind,
        "description": description,
        "overall_pass": bool(gates.get("overall_pass", False)),
        "top5_unique_groups": int(diversity.get("top5_unique_groups", 0) or 0),
        "top10_unique_groups": int(diversity.get("top10_unique_groups", 0) or 0),
        "top5_unique_anchor_count": int(diversity.get("top5_unique_anchor_count", 0) or 0),
        "top5_max_same_anchor_count": int(diversity.get("top5_max_same_anchor_count", 0) or 0),
        "top5_care_process_count": int(diversity.get("top5_care_process_count", 0) or 0),
        "top5_score_min": float(diversity.get("top5_score_min", 0.0) or 0.0),
        "top10_unique_groups_ceiling": int(diversity.get("top10_unique_groups_ceiling", diversity.get("top10_unique_groups", 0)) or 0),
        "program_count": int(summary.get("program_count", len(summary.get("contrastive_programs", []) or [])) or 0),
        "failure_reasons": _failure_reasons(gates),
        "summary_path": str(run_dir / "mimic_iv_summary.json"),
        "profile_path": str(profile_path),
        "active_components": {
            "transfer_target_active": int(filters.get("transfer_baseline_top5_unique_groups", -1) or -1) >= 0,
            "feature_grouping_mode": str(filters.get("program_mechanism_group_mode", "")),
            "program_mechanism_feature_score_floor_ratio": _float_or_none(filters.get("program_mechanism_feature_score_floor_ratio")),
            "rule_anchor_diversity_weight": _float_or_none(filters.get("rule_anchor_diversity_weight")),
            "program_anchor_diversity_weight": _float_or_none(filters.get("program_anchor_diversity_weight")),
            "program_mechanism_diversity_weight": _float_or_none(filters.get("program_mechanism_diversity_weight")),
            "rule_significance_weight": _float_or_none(filters.get("rule_significance_weight")),
            "rule_leadtime_quality_weight": _float_or_none(filters.get("rule_leadtime_quality_weight")),
            "program_leadtime_diversity_weight": _float_or_none(filters.get("program_leadtime_diversity_weight")),
        },
    }
    return row


def attach_reference_deltas(rows: list[dict[str, Any]], reference_name: str) -> list[dict[str, Any]]:
    ref = next(row for row in rows if row["name"] == reference_name)
    for row in rows:
        row["delta_vs_reference"] = {
            "top5_unique_groups": int(row["top5_unique_groups"]) - int(ref["top5_unique_groups"]),
            "top10_unique_groups": int(row["top10_unique_groups"]) - int(ref["top10_unique_groups"]),
            "top5_unique_anchor_count": int(row["top5_unique_anchor_count"]) - int(ref["top5_unique_anchor_count"]),
            "top5_score_min": float(row["top5_score_min"]) - float(ref["top5_score_min"]),
        }
        row["attribution_status"] = classify_variant(row, ref)
    return rows


def classify_variant(row: dict[str, Any], reference: dict[str, Any]) -> str:
    if row["name"] == reference["name"]:
        return "reference"
    delta = dict(row.get("delta_vs_reference", {}) or {})
    if row["name"] == "ablate_transfer_aware_term":
        if (
            row["overall_pass"] == reference["overall_pass"]
            and int(delta.get("top5_unique_groups", 0)) == 0
            and int(delta.get("top10_unique_groups", 0)) == 0
            and abs(float(delta.get("top5_score_min", 0.0))) < 1e-9
        ):
            return "inactive_on_internal_slice"
        return "contributes_to_locked_selection"
    if row["variant_kind"] == "core_ablation":
        if not row["overall_pass"]:
            return "essential"
        if (
            int(delta.get("top5_unique_groups", 0)) <= -1
            or int(delta.get("top10_unique_groups", 0)) <= -1
            or float(delta.get("top5_score_min", 0.0)) <= -0.1
        ):
            return "essential"
        return "weak_or_slice_specific"
    if row["variant_kind"] == "augmentation_probe":
        if row["overall_pass"] and (
            int(delta.get("top5_unique_groups", 0)) > 0
            or int(delta.get("top10_unique_groups", 0)) > 0
            or float(delta.get("top5_score_min", 0.0)) > 0.05
        ):
            return "candidate_future_upgrade"
        return "demote_from_core_claim"
    return "unclassified"


def build_bridge_contract_note(bridge_summary_path: Path, supervised_summary_path: Path) -> dict[str, Any]:
    bridge_payload = _load_json(bridge_summary_path)
    bridge_rows = dict(bridge_payload.get("paper_rows", bridge_payload) or {})
    bridge_auprc = {
        method: float(row.get("test_metrics", {}).get("auprc", 0.0) or 0.0)
        for method, row in bridge_rows.items()
    }
    supervised_payload = _load_json(supervised_summary_path)
    supervised_rows = dict(supervised_payload.get("models", {}) or {})
    best_name = ""
    best_auprc = -1.0
    for model_name, row in supervised_rows.items():
        auprc = float(row.get("internal_auprc", 0.0) or 0.0)
        if auprc > best_auprc:
            best_name = str(model_name)
            best_auprc = auprc
    return {
        "component": "bridge_freezing",
        "role": "evaluation_contract",
        "status": "demoted_from_core_algorithm_claim",
        "reason": "Unfreezing the bridge would change the comparator family and break cross-method fairness, so bridge freezing is held fixed rather than optimized as a score term.",
        "shared_bridge_auprc": bridge_auprc,
        "best_supervised_reference": {
            "model_name": best_name,
            "internal_auprc": best_auprc,
        },
    }


def build_interpretation(rows: list[dict[str, Any]], bridge_note: dict[str, Any]) -> list[str]:
    lookup = {row["name"]: row for row in rows}
    bullets: list[str] = []
    diversity = lookup.get("ablate_diversity_control")
    if diversity is not None:
        bullets.append(
            "Diversity control: "
            f"{diversity['attribution_status']} "
            f"(top5/top10 groups delta {diversity['delta_vs_reference']['top5_unique_groups']}/"
            f"{diversity['delta_vs_reference']['top10_unique_groups']}, "
            f"overall_pass={diversity['overall_pass']})."
        )
    grouping = lookup.get("ablate_feature_grouping")
    if grouping is not None:
        bullets.append(
            "Feature-level grouping: "
            f"{grouping['attribution_status']} "
            f"(top5/top10 groups delta {grouping['delta_vs_reference']['top5_unique_groups']}/"
            f"{grouping['delta_vs_reference']['top10_unique_groups']}, "
            f"overall_pass={grouping['overall_pass']})."
        )
    transfer = lookup.get("ablate_transfer_aware_term")
    if transfer is not None:
        bullets.append(
            "Transfer-aware term: "
            f"{transfer['attribution_status']} "
            f"(delta top5/top10 groups {transfer['delta_vs_reference']['top5_unique_groups']}/"
            f"{transfer['delta_vs_reference']['top10_unique_groups']}, "
            f"delta score {transfer['delta_vs_reference']['top5_score_min']:.3f})."
        )
    significance = lookup.get("probe_significance_weighting")
    if significance is not None:
        bullets.append(
            "Significance weighting probe: "
            f"{significance['attribution_status']} "
            f"(delta top5/top10 groups {significance['delta_vs_reference']['top5_unique_groups']}/"
            f"{significance['delta_vs_reference']['top10_unique_groups']}, "
            f"delta score {significance['delta_vs_reference']['top5_score_min']:.3f})."
        )
    leadtime = lookup.get("probe_leadtime_terms")
    if leadtime is not None:
        bullets.append(
            "Lead-time probe: "
            f"{leadtime['attribution_status']} "
            f"(delta top5/top10 groups {leadtime['delta_vs_reference']['top5_unique_groups']}/"
            f"{leadtime['delta_vs_reference']['top10_unique_groups']}, "
            f"delta score {leadtime['delta_vs_reference']['top5_score_min']:.3f})."
        )
    bullets.append(
        "Bridge freezing: "
        f"{bridge_note['status']} "
        f"(shared bridge AUPRC range "
        f"{min(bridge_note['shared_bridge_auprc'].values()):.3f}-"
        f"{max(bridge_note['shared_bridge_auprc'].values()):.3f}, "
        f"best supervised reference {bridge_note['best_supervised_reference']['model_name']}="
        f"{bridge_note['best_supervised_reference']['internal_auprc']:.3f})."
    )
    return bullets


def build_markdown_report(
    *,
    rows: list[dict[str, Any]],
    bridge_note: dict[str, Any],
    summary_path: Path,
) -> str:
    lines = [
        "# QUALITY CHECK - component_ablation_v1",
        "",
        f"- summary_json: {summary_path}",
        "",
        "## Component Rows",
        "| Variant | kind | overall_pass | top5_groups | top10_groups | top5_anchor | top5_score_min | delta_top5 | delta_top10 | delta_score | status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        delta = row["delta_vs_reference"]
        lines.append(
            f"| {row['name']} | {row['variant_kind']} | {row['overall_pass']} | "
            f"{row['top5_unique_groups']} | {row['top10_unique_groups']} | "
            f"{row['top5_unique_anchor_count']} | {row['top5_score_min']:.6f} | "
            f"{delta['top5_unique_groups']} | {delta['top10_unique_groups']} | "
            f"{delta['top5_score_min']:.6f} | {row['attribution_status']} |"
        )
    lines.extend(
        [
            "",
            "## Bridge Contract Note",
            f"- role: {bridge_note['role']}",
            f"- status: {bridge_note['status']}",
            f"- reason: {bridge_note['reason']}",
            "",
            "## Interpretation",
        ]
    )
    for bullet in build_interpretation(rows, bridge_note):
        lines.append(f"- {bullet}")
    lines.extend(["", "## Artifact Links"])
    for row in rows:
        lines.append(f"- {row['name']}: {row['summary_path']}")
    return "\n".join(lines) + "\n"


def run_variant(
    *,
    python_bin: str,
    input_dir: Path,
    out_dir: Path,
    limit: int,
    seed: int,
    name: str,
    variant_kind: str,
    description: str,
    profile: dict[str, Any],
) -> dict[str, Any]:
    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    profile_path = run_dir / f"{name}_profile.json"
    _write_json(profile_path, profile)
    cmd = [
        python_bin,
        str(ROOT / "scripts/run_mimic_experiment.py"),
        "--input",
        str(input_dir),
        "--out-dir",
        str(run_dir),
        "--limit",
        str(limit),
        "--episode-sampling-seed",
        str(seed),
        "--shadow-predictive-seed",
        str(seed),
        "--profile-json",
        str(profile_path),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    summary_path = run_dir / "mimic_iv_summary.json"
    summary = _load_json(summary_path)
    return summarize_run(
        name=name,
        variant_kind=variant_kind,
        description=description,
        summary=summary,
        run_dir=run_dir,
        profile_path=profile_path,
    )


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_profile = build_reference_profile()
    baseline_row = run_variant(
        python_bin=args.python_bin,
        input_dir=input_dir,
        out_dir=out_dir,
        limit=args.limit,
        seed=args.seed,
        name="reference_no_transfer_target",
        variant_kind="baseline_probe",
        description="Formal locked profile before activating the transfer-aware target.",
        profile=baseline_profile,
    )

    variant_specs = build_variant_profiles(baseline_row)
    rows = [baseline_row]
    for spec in variant_specs:
        rows.append(
            run_variant(
                python_bin=args.python_bin,
                input_dir=input_dir,
                out_dir=out_dir,
                limit=args.limit,
                seed=args.seed,
                name=str(spec["name"]),
                variant_kind=str(spec["variant_kind"]),
                description=str(spec["description"]),
                profile=dict(spec["profile"]),
            )
        )

    rows = attach_reference_deltas(rows, reference_name="reference_locked_full")
    bridge_note = build_bridge_contract_note(
        bridge_summary_path=Path(args.bridge_summary),
        supervised_summary_path=Path(args.supervised_summary),
    )
    summary = {
        "protocol": {
            "input": str(input_dir),
            "limit": int(args.limit),
            "seed": int(args.seed),
            "strict_profile": str(STRICT_PROFILE_PATH),
            "formal_locked_overrides": FORMAL_LOCKED_OVERRIDES,
            "transfer_tolerances": TRANSFER_TOLERANCES,
        },
        "reference_transfer_baseline": {
            "top5_unique_groups": baseline_row["top5_unique_groups"],
            "top10_unique_groups": baseline_row["top10_unique_groups"],
            "top5_score_min": baseline_row["top5_score_min"],
        },
        "variants": rows,
        "bridge_freezing_contract": bridge_note,
        "interpretation": build_interpretation(rows, bridge_note),
    }
    summary_path = out_dir / "component_ablation_summary.json"
    report_path = out_dir / "QUALITY_CHECK_component_ablation.md"
    _write_json(summary_path, summary)
    report_path.write_text(
        build_markdown_report(rows=rows, bridge_note=bridge_note, summary_path=summary_path),
        encoding="utf-8",
    )
    print(f"[INFO] Component ablation summary: {summary_path}")
    print(f"[INFO] Component ablation report: {report_path}")


if __name__ == "__main__":
    main()
