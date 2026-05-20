#!/usr/bin/env python3
"""Run method-specific decoder selection on discovery firing matrices.

This is the adaptive internal arm of the decoder-entanglement audit.  Unlike the
frozen LR bridge, each discovery method independently selects a decoder family
and hyperparameters on validation when available; if no validation split exists
in the bundle, it uses deterministic stratified cross-validation on train and
then reports the held-out test metric.  The experiment is internal only because
the current comparator discovery bundle does not contain external per-program
firings for cohort-adaptive repair.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.icu.comparators.bridge import build_bridge_features  # noqa: E402
from src.icu.comparators.metrics import compute_binary_metrics  # noqa: E402


PAPER_METHOD_MAP = {
    "prefixspan": "PrefixSpan",
    "rulegrowth": "RuleGrowth",
    "matrix_profile": "Matrix Profile",
    "shapelet": "Shapelet",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8")


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _split_firings_by_method(
    firings: dict[str, dict[str, dict[str, dict[str, Any]]]],
    expected_methods: set[str] | None = None,
) -> dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]]:
    methods = set(expected_methods or set())
    for episodes in firings.values():
        for programs in episodes.values():
            for pdata in programs.values():
                methods.add(str(pdata.get("method", "unknown")))

    result: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    for method in sorted(methods):
        result[method] = {}
        for split_name, episodes in firings.items():
            result[method][split_name] = {}
            for episode_id, programs in episodes.items():
                result[method][split_name][episode_id] = {
                    pid: pdata for pid, pdata in programs.items() if str(pdata.get("method")) == method
                }
    return result


def _candidate_decoders(seed: int) -> list[tuple[str, Any]]:
    return [
        (
            "lr_c0.01",
            make_pipeline(
                StandardScaler(with_mean=False),
                LogisticRegression(C=0.01, max_iter=1000, random_state=int(seed), class_weight="balanced"),
            ),
        ),
        (
            "lr_c0.1",
            make_pipeline(
                StandardScaler(with_mean=False),
                LogisticRegression(C=0.1, max_iter=1000, random_state=int(seed), class_weight="balanced"),
            ),
        ),
        (
            "lr_c1",
            make_pipeline(
                StandardScaler(with_mean=False),
                LogisticRegression(C=1.0, max_iter=1000, random_state=int(seed), class_weight="balanced"),
            ),
        ),
        (
            "lr_c10",
            make_pipeline(
                StandardScaler(with_mean=False),
                LogisticRegression(C=10.0, max_iter=1000, random_state=int(seed), class_weight="balanced"),
            ),
        ),
        (
            "rf_depth2",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=2,
                min_samples_leaf=2,
                random_state=int(seed),
                class_weight="balanced_subsample",
            ),
        ),
        (
            "rf_depth4",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=4,
                min_samples_leaf=2,
                random_state=int(seed),
                class_weight="balanced_subsample",
            ),
        ),
        (
            "hist_gbdt_l0.03_leaf7",
            HistGradientBoostingClassifier(
                random_state=int(seed),
                learning_rate=0.03,
                max_iter=200,
                max_leaf_nodes=7,
                l2_regularization=1.0,
            ),
        ),
        (
            "hist_gbdt_l0.05_leaf15",
            HistGradientBoostingClassifier(
                random_state=int(seed),
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=15,
                l2_regularization=1.0,
            ),
        ),
        (
            "svc_rbf_c1",
            make_pipeline(
                StandardScaler(with_mean=False),
                SVC(C=1.0, kernel="rbf", probability=True, random_state=int(seed), class_weight="balanced"),
            ),
        ),
    ]


def _select_decoder(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[str, Any, list[dict[str, Any]], str]:
    candidates = _candidate_decoders(seed)
    rows: list[dict[str, Any]] = []
    if x_train.shape[0] == 0 or x_train.shape[1] == 0 or np.unique(y_train).size < 2:
        return "unfit", None, rows, "insufficient_training_data"

    use_validation = x_val.shape[0] > 0 and np.unique(y_val).size >= 2
    if use_validation:
        selection_mode = "validation"
        fit_x = x_train
        fit_y = y_train
        for name, model in candidates:
            model.fit(fit_x, fit_y)
            prob = model.predict_proba(x_val)[:, 1]
            score = float(average_precision_score(y_val, prob))
            rows.append({"decoder": name, "selection_auprc": score})
    else:
        class_counts = np.bincount(y_train.astype(int), minlength=2)
        folds = int(min(5, max(2, int(class_counts.min()))))
        selection_mode = f"train_cv_{folds}fold"
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed))
        for name, model in candidates:
            scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="average_precision")
            rows.append(
                {
                    "decoder": name,
                    "selection_auprc": float(np.mean(scores)),
                    "selection_auprc_std": float(np.std(scores)),
                }
            )

    best_row = max(rows, key=lambda row: (_safe_float(row.get("selection_auprc")), str(row.get("decoder"))))
    best_name = str(best_row["decoder"])
    best_model = None
    for name, model in _candidate_decoders(seed):
        if name == best_name:
            best_model = model
            break
    if best_model is None:
        raise RuntimeError(f"selected decoder not found: {best_name}")

    if use_validation:
        fit_x = np.vstack([x_train, x_val])
        fit_y = np.concatenate([y_train, y_val])
    else:
        fit_x = x_train
        fit_y = y_train
    best_model.fit(fit_x, fit_y)
    return best_name, best_model, rows, selection_mode


def _method_rows(
    per_method_firings: dict[str, dict[str, dict]],
    labels: dict[str, list],
    manifest: dict,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    y_train = np.asarray(labels.get("train", []), dtype=int)
    y_val = np.asarray(labels.get("val", []), dtype=int)
    y_test = np.asarray(labels.get("test", []), dtype=int)

    for method_key, method_firings in sorted(per_method_firings.items()):
        if method_key not in PAPER_METHOD_MAP:
            continue
        x_train, feature_names = build_bridge_features(method_firings.get("train", {}), manifest)
        x_val, _ = build_bridge_features(method_firings.get("val", {}), manifest, feature_names=feature_names)
        x_test, _ = build_bridge_features(method_firings.get("test", {}), manifest, feature_names=feature_names)
        best_name, best_model, selection_rows, selection_mode = _select_decoder(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            seed=int(seed),
        )
        if best_model is None or x_test.shape[0] == 0:
            metrics = {}
        else:
            prob = best_model.predict_proba(x_test)[:, 1]
            metrics = compute_binary_metrics(y_test, prob)
        rows.append(
            {
                "method": method_key,
                "paper_method": PAPER_METHOD_MAP.get(method_key, method_key),
                "feature_count": int(x_train.shape[1]),
                "train_count": int(x_train.shape[0]),
                "val_count": int(x_val.shape[0]),
                "test_count": int(x_test.shape[0]),
                "selection_mode": selection_mode,
                "selected_decoder": best_name,
                "selection_grid": selection_rows,
                "method_specific_metrics": metrics,
                "method_specific_auprc": _safe_float(metrics.get("auprc")),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run method-specific decoder counterfactual")
    parser.add_argument("--discovery-bundle", required=True)
    parser.add_argument("--execution-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_json(Path(args.discovery_bundle))
    manifest = _load_json(Path(args.execution_manifest))
    per_method_firings = _split_firings_by_method(
        bundle.get("episode_level_firings", {}),
        expected_methods=set(PAPER_METHOD_MAP.keys()),
    )
    rows = _method_rows(
        per_method_firings=per_method_firings,
        labels=bundle.get("labels", {}),
        manifest=manifest,
        seed=int(args.seed),
    )
    values = [_safe_float(row.get("method_specific_auprc")) for row in rows]
    values = [v for v in values if np.isfinite(v)]
    result = {
        "contract": {
            "audit_name": out_dir.name,
            "input_bundle": str(args.discovery_bundle),
            "execution_manifest": str(args.execution_manifest),
            "seed": int(args.seed),
            "status": "internal_method_specific_decoder_selection",
            "external_adaptive_repair_status": "not_run_no_external_per_program_firings_in_bundle",
        },
        "rows": rows,
        "summary": {
            "n_methods": len(rows),
            "max_method_specific_auprc": float(max(values)) if values else float("nan"),
            "mean_method_specific_auprc": float(np.mean(values)) if values else float("nan"),
            "interpretation": (
                "Each method selects its own decoder/hyperparameters internally. "
                "This measures decoder entanglement; it is not part of the fixed-contract score."
            ),
        },
    }
    out_path = out_dir / "method_specific_decoder_summary.json"
    _write_json(out_path, result)
    for row in rows:
        print(
            "[INFO] "
            f"{row['paper_method']}: selected={row['selected_decoder']} "
            f"mode={row['selection_mode']} AUPRC={row['method_specific_auprc']:.3f}"
        )
    print(f"[INFO] wrote {out_path}")


if __name__ == "__main__":
    main()
