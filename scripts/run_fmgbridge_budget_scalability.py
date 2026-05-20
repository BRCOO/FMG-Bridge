#!/usr/bin/env python3
"""Run FMG-Bridge episode-budget and scalability probes.

This is a reviewer-facing audit for the mechanism-discovery pipeline itself.
It runs the locked FMG-Bridge profile at several episode budgets, extracts
mechanism-quality gates, candidate counts, and mining timings, and writes a
compact summary that can be merged into the ICDE evidence bundle.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_component_ablation_upgrade import build_reference_profile  # noqa: E402


DEFAULT_INPUT = ROOT / "data" / "processed" / "mimic-iv-full-cw3-gap0-real" / "mimic-iv"
DEFAULT_OUT_DIR = ROOT / "artifacts" / "results" / "mimic_iv" / "fmgbridge_budget_scalability_v1"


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


def _timing_summary(summary: dict[str, Any]) -> dict[str, Any]:
    stage_totals: dict[str, float] = {}
    motif_count = 0
    rule_count = 0
    for run in summary.get("runs", []) or []:
        for stage, seconds in (run.get("timings", {}) or {}).items():
            stage_totals[str(stage)] = stage_totals.get(str(stage), 0.0) + _safe_float(seconds)
        motif_count += int(run.get("motif_count", 0) or 0)
        rule_count += int(run.get("rule_count", 0) or 0)
    total_stage_seconds = float(sum(v for v in stage_totals.values() if math.isfinite(v)))
    return {
        "stage_seconds": stage_totals,
        "total_stage_seconds": total_stage_seconds,
        "mean_stage_seconds_per_episode": (
            total_stage_seconds / max(int(summary.get("run_count", 0) or 0), 1)
        ),
        "motif_count_total": int(motif_count),
        "rule_count_total": int(rule_count),
    }


def _mechanism_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    qc = dict(summary.get("contrastive_qc", {}) or {})
    diversity = dict(qc.get("mechanism_diversity", {}) or {})
    gates = dict(summary.get("algorithm_ready_gates", {}) or {})
    candidate_pool = dict(summary.get("contrastive_rule_candidate_pool", {}) or {})
    constrained = dict(summary.get("program_constrained_selection", {}) or {})
    programs = list(summary.get("contrastive_programs", []) or [])

    top5 = programs[:5]
    top10 = programs[:10]

    def _group_count(items: list[dict[str, Any]]) -> int:
        groups: set[str] = set()
        for program in items:
            groups.update(str(g) for g in program.get("mechanism_groups", []) or [])
        return len(groups)

    return {
        "overall_pass": bool(gates.get("overall_pass", False)),
        "top5_unique_groups": int(diversity.get("top5_unique_groups", _group_count(top5)) or 0),
        "top10_unique_groups": int(diversity.get("top10_unique_groups", _group_count(top10)) or 0),
        "top5_unique_anchor_count": int(diversity.get("top5_unique_anchor_count", 0) or 0),
        "top5_max_same_anchor_count": int(diversity.get("top5_max_same_anchor_count", 0) or 0),
        "top5_care_process_count": int(diversity.get("top5_care_process_count", 0) or 0),
        "top5_score_min": _safe_float(diversity.get("top5_score_min")),
        "all_unique_groups": int(diversity.get("all_unique_groups", 0) or 0),
        "candidate_pool_size": int(candidate_pool.get("candidate_pool_size", 0) or 0),
        "total_ranked_rules": int(candidate_pool.get("total_ranked_rules", 0) or 0),
        "candidate_anchor_unique_count": int(candidate_pool.get("candidate_anchor_unique_count", 0) or 0),
        "candidate_mechanism_unique_count": int(candidate_pool.get("candidate_mechanism_unique_count", 0) or 0),
        "program_count": int(len(programs)),
        "constrained_selection_pass": bool(constrained.get("all_constraints_pass", False)),
        "constrained_swap_count": int(constrained.get("second_stage_swap_count", 0) or 0),
    }


def _run_budget(
    *,
    python_bin: str,
    input_dir: Path,
    out_dir: Path,
    budget: int,
    seed: int,
    profile: dict[str, Any],
    cache_contrastive_inputs: bool = True,
    recover_from_contrastive_cache: bool = False,
    max_ranked_rules: int = 0,
) -> dict[str, Any]:
    run_dir = out_dir / f"budget_{budget}"
    run_dir.mkdir(parents=True, exist_ok=True)
    profile_path = run_dir / "locked_profile.json"
    _write_json(profile_path, profile)
    cmd = [
        python_bin,
        str(ROOT / "scripts" / "run_mimic_experiment.py"),
        "--input",
        str(input_dir),
        "--out-dir",
        str(run_dir),
        "--limit",
        str(int(budget)),
        "--episode-sampling-seed",
        str(int(seed)),
        "--shadow-predictive-seed",
        str(int(seed)),
        "--profile-json",
        str(profile_path),
    ]
    if not bool(cache_contrastive_inputs):
        cmd.append("--no-cache-contrastive-inputs")
    if bool(recover_from_contrastive_cache):
        if not bool(cache_contrastive_inputs):
            raise ValueError("cache-backed recovery requires contrastive input caching")
        cmd.append("--stop-after-contrastive-cache")
    wall_start = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    if bool(recover_from_contrastive_cache):
        cache_path = run_dir / "contrastive_inputs.json"
        if not cache_path.exists():
            raise FileNotFoundError(f"contrastive cache not found after mining: {cache_path}")
        resume_cmd = [
            python_bin,
            str(ROOT / "scripts" / "resume_fmgbridge_from_contrastive_cache.py"),
            "--run-dir",
            str(run_dir),
            "--profile-json",
            str(profile_path),
            "--cache",
            str(cache_path),
            "--output",
            str(run_dir / "mimic_iv_summary.json"),
        ]
        if int(max_ranked_rules) > 0:
            resume_cmd.extend(["--max-ranked-rules", str(int(max_ranked_rules))])
        subprocess.run(resume_cmd, cwd=ROOT, check=True)
    wall_seconds = time.perf_counter() - wall_start
    summary_path = run_dir / "mimic_iv_summary.json"
    summary = _load_json(summary_path)
    timing = _timing_summary(summary)
    mechanism = _mechanism_metrics(summary)
    return {
        "budget": int(budget),
        "seed": int(seed),
        "run_count": int(summary.get("run_count", 0) or 0),
        "wall_seconds": float(wall_seconds),
        "summary_path": str(summary_path),
        "profile_path": str(profile_path),
        **timing,
        **mechanism,
    }


def _row_from_existing_run(run_dir: Path, budget: int, seed: int) -> dict[str, Any] | None:
    summary_path = run_dir / "mimic_iv_summary.json"
    profile_path = run_dir / "locked_profile.json"
    if not summary_path.exists():
        return None
    summary = _load_json(summary_path)
    timing = _timing_summary(summary)
    mechanism = _mechanism_metrics(summary)
    return {
        "budget": int(budget),
        "seed": int(seed),
        "run_count": int(summary.get("run_count", 0) or 0),
        "wall_seconds": float("nan"),
        "summary_path": str(summary_path),
        "profile_path": str(profile_path) if profile_path.exists() else "",
        "recovered_from_existing_summary": True,
        **timing,
        **mechanism,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: int(row["budget"]))
    budgets = [int(r["budget"]) for r in ordered]
    stage_seconds = [_safe_float(r.get("total_stage_seconds")) for r in ordered]
    candidate_counts = [int(r.get("candidate_pool_size", 0) or 0) for r in ordered]

    scaling: dict[str, Any] = {}
    if len(ordered) >= 2:
        first = ordered[0]
        last = ordered[-1]
        budget_ratio = int(last["budget"]) / max(int(first["budget"]), 1)
        time_ratio = _safe_float(last.get("total_stage_seconds")) / max(_safe_float(first.get("total_stage_seconds")), 1e-12)
        scaling = {
            "first_budget": int(first["budget"]),
            "last_budget": int(last["budget"]),
            "budget_ratio": float(budget_ratio),
            "stage_time_ratio": float(time_ratio),
            "sublinear_stage_time_ratio_vs_budget": bool(time_ratio <= budget_ratio),
        }

    return {
        "n_budget_points": len(ordered),
        "budgets": budgets,
        "all_pass_proportion": float(
            sum(1 for row in ordered if bool(row.get("overall_pass"))) / max(len(ordered), 1)
        ),
        "top5_unique_groups_min": int(min(int(r.get("top5_unique_groups", 0) or 0) for r in ordered)) if ordered else 0,
        "top10_unique_groups_min": int(min(int(r.get("top10_unique_groups", 0) or 0) for r in ordered)) if ordered else 0,
        "top5_score_min_min": float(min(_safe_float(r.get("top5_score_min")) for r in ordered)) if ordered else float("nan"),
        "candidate_pool_size_min": int(min(candidate_counts)) if candidate_counts else 0,
        "candidate_pool_size_max": int(max(candidate_counts)) if candidate_counts else 0,
        "total_stage_seconds_min": float(min(stage_seconds)) if stage_seconds else float("nan"),
        "total_stage_seconds_max": float(max(stage_seconds)) if stage_seconds else float("nan"),
        "scaling": scaling,
        "interpretation": (
            "FMG-Bridge budget scalability is measured by rerunning the locked mining pipeline "
            "at increasing episode budgets and auditing mechanism gates, candidate counts, and stage timings."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FMG-Bridge budget/scalability probes")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--budgets", default="20,40,80")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--keep-existing", action="store_true")
    parser.add_argument("--no-cache-contrastive-inputs", action="store_true", help="Avoid writing large contrastive_inputs.json caches for new budget runs.")
    parser.add_argument(
        "--recover-from-contrastive-cache",
        action="store_true",
        help="For new runs, stop after writing contrastive_inputs.json and build mimic_iv_summary.json with the streaming recovery path.",
    )
    parser.add_argument(
        "--max-ranked-rules",
        type=int,
        default=0,
        help="When recovering from contrastive cache, cap ranked rules used for program selection while preserving full candidate-count diagnostics.",
    )
    parser.add_argument(
        "--summarize-existing",
        action="store_true",
        help="Do not run new mining jobs; summarize completed budget_*/mimic_iv_summary.json directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if out_dir.exists() and not args.keep_existing:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    budgets = sorted(set(_parse_csv_ints(args.budgets)))
    if not budgets:
        raise ValueError("at least one budget is required")

    profile = build_reference_profile()
    rows = []
    if bool(args.summarize_existing):
        for budget in budgets:
            row = _row_from_existing_run(out_dir / f"budget_{budget}", budget=int(budget), seed=int(args.seed))
            if row is None:
                print(f"[WARN] missing completed summary for N={budget}; skipping")
                continue
            rows.append(row)
            print(
                "[INFO] recovered "
                f"N={budget} pass={row['overall_pass']} "
                f"top5/top10={row['top5_unique_groups']}/{row['top10_unique_groups']} "
                f"stage_s={row['total_stage_seconds']:.3f} candidates={row['candidate_pool_size']}"
            )
        result = {
            "contract": {
                "audit_name": out_dir.name,
                "input": str(args.input),
                "budgets": budgets,
                "seed": int(args.seed),
                "profile": "formal_locked_profile",
                "status": "supplementary_scalability_check_recovered_existing",
            },
            "rows": rows,
            "summary": _summarize(rows),
        }
        out_path = out_dir / "fmgbridge_budget_scalability_summary.json"
        _write_json(out_path, result)
        print(f"[INFO] wrote {out_path}")
        return

    for budget in budgets:
        print(f"[INFO] FMG-Bridge budget probe N={budget}")
        row = _run_budget(
            python_bin=str(args.python_bin),
            input_dir=Path(args.input),
            out_dir=out_dir,
            budget=int(budget),
            seed=int(args.seed),
            profile=profile,
            cache_contrastive_inputs=not bool(args.no_cache_contrastive_inputs),
            recover_from_contrastive_cache=bool(args.recover_from_contrastive_cache),
            max_ranked_rules=int(args.max_ranked_rules),
        )
        rows.append(row)
        print(
            "[INFO] "
            f"N={budget} pass={row['overall_pass']} "
            f"top5/top10={row['top5_unique_groups']}/{row['top10_unique_groups']} "
            f"stage_s={row['total_stage_seconds']:.3f} candidates={row['candidate_pool_size']}"
        )

    result = {
        "contract": {
            "audit_name": out_dir.name,
            "input": str(args.input),
            "budgets": budgets,
            "seed": int(args.seed),
            "profile": "formal_locked_profile",
            "status": "supplementary_scalability_check",
        },
        "rows": rows,
        "summary": _summarize(rows),
    }
    out_path = out_dir / "fmgbridge_budget_scalability_summary.json"
    _write_json(out_path, result)
    print(f"[INFO] wrote {out_path}")


if __name__ == "__main__":
    main()
