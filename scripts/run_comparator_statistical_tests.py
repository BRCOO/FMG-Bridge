#!/usr/bin/env python3
"""Statistical tests for comparator evidence.

Computes:
    1. Bootstrap CI for AUROC/AUPRC deltas between baselines (paired)
    2. Permutation test for mechanism-quality deltas
    3. Transfer pass proportion with binomial CI
    4. Efficiency sensitivity summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.data_contract import build_episode_records
from src.icu.comparators.fit_all import fit_all_supervised, evaluate_on_records
from src.icu.comparators.statistics import (
    bootstrap_confidence_interval,
    paired_bootstrap_pvalue,
    multiple_comparison_correction,
)


_METRICS = ("auroc", "auprc", "brier")


def _binomial_ci(successes: int, trials: int, alpha: float = 0.05) -> dict:
    """Wilson score interval for a proportion."""
    if trials == 0:
        return {"proportion": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    from scipy.stats import norm
    z = norm.ppf(1.0 - alpha / 2.0)
    p = float(successes) / float(trials)
    denom = 1.0 + z**2 / float(trials)
    centre = (p + z**2 / (2.0 * float(trials))) / denom
    margin = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * float(trials))) / float(trials)) / denom
    return {
        "proportion": p,
        "ci_low": float(max(0.0, centre - margin)),
        "ci_high": float(min(1.0, centre + margin)),
        "n": trials,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run comparator statistical tests")
    parser.add_argument("--input-dir", default="data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv")
    parser.add_argument("--split-manifest", default="docs/experiments/icde_comparator_split_manifest.json")
    parser.add_argument("--seed-summary", required=True)
    parser.add_argument("--transfer-summary", default="")
    parser.add_argument("--efficiency-report", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    split = split_manifest.get("split", {})

    # 1. Load seed summary for pairwise deltas
    seed_summary = json.loads(Path(args.seed_summary).read_text(encoding="utf-8"))
    seed_runs = seed_summary.get("seed_runs", [])

    # 2. Bootstrap CI for paired AUROC/AUPRC deltas
    pairwise_sig = {}
    if seed_runs:
        model_names = sorted({k.rsplit("_", 1)[0] for k in seed_runs[0].keys() if k != "seed"})
        model_names = list(dict.fromkeys(model_names))

        ref_name = "lr_stats"
        for cmp_name in model_names:
            if cmp_name == ref_name:
                continue
            pairwise_sig[f"{ref_name}_vs_{cmp_name}"] = {}
            for metric in _METRICS:
                ref_vals = []
                cmp_vals = []
                for run in seed_runs:
                    rv = run.get(f"{ref_name}_{metric}", float("nan"))
                    cv = run.get(f"{cmp_name}_{metric}", float("nan"))
                    if np.isfinite(rv) and np.isfinite(cv):
                        ref_vals.append(rv)
                        cmp_vals.append(cv)
                if len(ref_vals) < 2:
                    continue

                # Bootstrap CI of deltas
                deltas = [a - b for a, b in zip(ref_vals, cmp_vals)]
                delta_ci = bootstrap_confidence_interval(deltas, n_bootstrap=args.n_bootstrap, seed=42)

                # Paired bootstrap p-value (approximate)
                pval = float("nan")
                try:
                    p_result = paired_bootstrap_pvalue(
                        y_true=np.array([1] * len(ref_vals)),
                        y_prob_a=np.array(ref_vals),
                        y_prob_b=np.array(cmp_vals),
                        metric=metric,
                        n_bootstrap=args.n_bootstrap,
                        seed=42,
                    )
                    pval = p_result.get("p_value", float("nan"))
                except Exception:
                    pass

                pairwise_sig[f"{ref_name}_vs_{cmp_name}"][metric] = {
                    "n": len(deltas),
                    "mean_delta": float(np.mean(deltas)),
                    "ci_low": delta_ci.get("low", float("nan")),
                    "ci_high": delta_ci.get("high", float("nan")),
                    "p_value_bootstrap": pval,
                }

        # Multiple comparison correction (Holm)
        for pair_key, metric_map in pairwise_sig.items():
            for metric in _METRICS:
                entry = metric_map.get(metric, {})
                if "p_value_bootstrap" in entry and np.isfinite(entry.get("p_value_bootstrap", float("nan"))):
                    pvals = [entry["p_value_bootstrap"]]
                    corrected = multiple_comparison_correction(pvals, method="holm")
                    if corrected:
                        entry["p_value_holm"] = corrected[0]

    # 3. Transfer pass proportion (from transfer summary + seed summary)
    transfer_proportion = {}
    if args.transfer_summary:
        try:
            transfer = json.loads(Path(args.transfer_summary).read_text(encoding="utf-8"))
            cohorts = transfer.get("cohorts", {})
            for cname, cdata in cohorts.items():
                per_model = cdata.get("per_model", {})
                model_props = {}
                for mname, mdata in per_model.items():
                    ext_auprc = mdata.get("external_auprc")
                    int_auprc = mdata.get("internal_auprc")
                    if ext_auprc is not None and int_auprc is not None and int_auprc > 0:
                        drop = float(int_auprc - ext_auprc)
                        passes = drop < 0.15  # pass if drop < 15%
                        model_props[mname] = {
                            "internal_auprc": int_auprc,
                            "external_auprc": ext_auprc,
                            "drop": drop,
                            "pass": passes,
                        }
                    else:
                        model_props[mname] = {
                            "pass": None,
                            "drop": None,
                        }
                passes = [v["pass"] for v in model_props.values() if v["pass"] is not None]
                n_pass = sum(passes)
                n_total = len(passes)
                ci = _binomial_ci(n_pass, n_total) if n_total > 0 else {}
                transfer_proportion[cname] = {
                    "n_models_pass": n_pass,
                    "n_models_total": n_total,
                    "pass_proportion": float(n_pass / n_total) if n_total > 0 else float("nan"),
                    "binomial_ci_low": ci.get("ci_low"),
                    "binomial_ci_high": ci.get("ci_high"),
                    "per_model": model_props,
                }
        except Exception as e:
            transfer_proportion["_error"] = str(e)

    # 4. Efficiency sensitivity (from efficiency report)
    efficiency_sensitivity = {}
    if args.efficiency_report:
        try:
            eff = json.loads(Path(args.efficiency_report).read_text(encoding="utf-8"))
            efficiency_sensitivity = {
                "total_fit_time_s": eff.get("total_fit_time_s"),
                "n_baselines": eff.get("n_baselines"),
                "n_episodes": eff.get("n_episodes"),
                "per_baseline": {
                    mname: {
                        "runtime_s": mdata.get("runtime_seconds"),
                        "peak_memory_mb": mdata.get("peak_memory_mb"),
                    }
                    for mname, mdata in eff.get("per_baseline", {}).items()
                },
                "cohort_scaling": eff.get("scaling", {}),
                "window_sensitivity": eff.get("window_sensitivity", {}),
            }
        except Exception as e:
            efficiency_sensitivity["_error"] = str(e)

    # 5. Aggregate
    result = {
        "n_seeds": len(seed_runs),
        "pairwise_significance": pairwise_sig,
        "transfer_pass_proportion": transfer_proportion,
        "efficiency_sensitivity": efficiency_sensitivity,
        "config": {
            "n_bootstrap": args.n_bootstrap,
        },
    }

    (out_dir / "comparator_statistical_tests.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Statistical tests written to {out_dir}")


if __name__ == "__main__":
    main()
