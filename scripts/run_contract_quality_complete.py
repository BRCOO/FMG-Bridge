#!/usr/bin/env python3
"""Build the closed contract-quality table for the ICDE draft.

This runner intentionally emits only completed numeric evidence.  It fits the
same frozen LR bridge for FMG-Bridge and for each discovery baseline, then
applies the learned bridge coordinates to balanced eICU and HiRID-ext external
episode sets without cohort-specific repair.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_comparator_discovery_pack import (  # noqa: E402
    _extract_event_sequence,
    _program_fires,
)
from scripts.run_comparator_bridge_eval import _split_firings_by_method  # noqa: E402
from src.icu.comparators.bridge import (  # noqa: E402
    build_bridge_features,
    select_best_logistic_probe,
)
from src.icu.comparators.data_contract import EpisodeRecord, load_episode_index  # noqa: E402
from src.icu.comparators.mechanism_quality import compute_redundancy_penalty  # noqa: E402
from src.icu.comparators.metrics import compute_binary_metrics  # noqa: E402


METHODS = {
    "prefixspan": "PrefixSpan",
    "rulegrowth": "RuleGrowth",
    "matrix_profile": "Matrix Profile",
    "shapelet": "Shapelet",
}

PAPER_TO_METHOD = {paper: key for key, paper in METHODS.items()}

SHARED_CORE = {
    "HR",
    "RR",
    "SpO2",
    "MAP",
    "Lactate",
    "Creatinine",
    "vasopressor_on",
}

CANONICAL_18 = {
    "HR",
    "RR",
    "SpO2",
    "SBP",
    "DBP",
    "MAP",
    "Temp",
    "ventilation_on",
    "Lactate",
    "pH",
    "Creatinine",
    "Glucose",
    "Bilirubin_Total",
    "WBC",
    "Platelets",
    "vasopressor_on",
    "sedation_on",
    "urine_output",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")


def _base_feature(token: str) -> str:
    text = str(token)
    return text.split(":", 1)[0]


def _program_features(program: dict[str, Any], method_key: str | None = None) -> set[str]:
    features: set[str] = set()
    for key in ("events", "antecedent", "consequent"):
        for token in program.get(key, []) or []:
            features.add(_base_feature(str(token)))
    for key in ("antecedent_features", "consequent_features"):
        for token in program.get(key, []) or []:
            features.add(_base_feature(str(token)))
    feature = program.get("feature")
    if feature is not None:
        features.add(_base_feature(str(feature)))
    if not features and method_key in {"matrix_profile", "shapelet"}:
        feature_index = program.get("feature_index")
        if feature_index is not None:
            features.add(f"feature_{feature_index}")
    return {f for f in features if f}


def _baseline_program_features(program: dict[str, Any], method_key: str) -> set[str]:
    if method_key in {"matrix_profile", "shapelet"} and program.get("feature") is not None:
        return {_base_feature(str(program.get("feature")))}
    return _program_features(program, method_key=method_key)


def _fit_bridge_with_model(
    train_programs: dict[str, Any],
    val_programs: dict[str, Any],
    test_programs: dict[str, Any],
    labels: dict[str, list[int]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    x_train, feature_names = build_bridge_features(train_programs, manifest)
    x_val, _ = build_bridge_features(val_programs, manifest, feature_names=feature_names)
    x_test, _ = build_bridge_features(test_programs, manifest, feature_names=feature_names)
    y_train = np.asarray(labels.get("train", []), dtype=int)
    y_val = np.asarray(labels.get("val", []), dtype=int)
    y_test = np.asarray(labels.get("test", []), dtype=int)

    best = select_best_logistic_probe(
        x_train,
        y_train,
        x_val,
        y_val,
        c_grid=manifest.get("logistic_probe_grid", [0.01, 0.1, 1.0, 10.0]),
        metric=manifest.get("bridge_selection_metric", "auprc"),
    )
    model = best.get("model")
    metrics = {}
    test_prob: list[float] = []
    if model is not None and x_test.shape[0] > 0 and y_test.shape[0] == x_test.shape[0]:
        prob = model.predict_proba(x_test)[:, 1]
        test_prob = [float(v) for v in prob]
        metrics = compute_binary_metrics(y_test, prob)
    return {
        "model": model,
        "feature_names": feature_names,
        "selected_c": best.get("selected_c"),
        "best_validation_score": best.get("best_validation_score"),
        "test_metrics": metrics,
        "test_prob": test_prob,
        "train_count": int(x_train.shape[0]),
        "val_count": int(x_val.shape[0]),
        "test_count": int(x_test.shape[0]),
        "feature_count": int(len(feature_names)),
    }


def _external_metrics(
    model: Any,
    feature_names: list[str],
    episode_firings: dict[str, dict[str, dict[str, float]]],
    labels: list[int],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    x_ext, _ = build_bridge_features(episode_firings, manifest, feature_names=feature_names)
    y_ext = np.asarray(labels, dtype=int)
    active = (x_ext > 0).any(axis=0) if x_ext.ndim == 2 and x_ext.shape[1] else np.asarray([], dtype=bool)
    survival = float(np.mean(active)) if active.size else 0.0
    density = float(np.mean(x_ext > 0)) if x_ext.size else 0.0
    metrics: dict[str, Any] = {}
    if model is not None and x_ext.shape[0] > 0 and y_ext.shape[0] == x_ext.shape[0]:
        prob = model.predict_proba(x_ext)[:, 1]
        metrics = compute_binary_metrics(y_ext, prob)
    return {
        "metrics": metrics,
        "episode_count": int(x_ext.shape[0]),
        "feature_count": int(x_ext.shape[1]) if x_ext.ndim == 2 else 0,
        "active_feature_count": int(np.sum(active)) if active.size else 0,
        "firing_survival_at_k": survival,
        "firing_density": density,
        "positive_ratio": float(np.mean(y_ext)) if y_ext.size else None,
    }


def _program_signature(program: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    antecedent = tuple(sorted(_base_feature(v) for v in program.get("antecedent_features", []) or []))
    consequent = tuple(sorted(_base_feature(v) for v in program.get("consequent_features", []) or []))
    if not antecedent and not consequent:
        all_features = tuple(sorted(_program_features(program)))
        return all_features, ()
    return antecedent, consequent


def _fmg_redundancy(programs: list[dict[str, Any]]) -> float:
    if not programs:
        return 0.0
    counts: dict[tuple[tuple[str, ...], tuple[str, ...]], int] = {}
    for program in programs:
        sig = _program_signature(program)
        counts[sig] = counts.get(sig, 0) + 1
    duplicates = sum(count - 1 for count in counts.values() if count > 1)
    return float(duplicates / max(1, len(programs)))


def _schema_survival(programs: list[dict[str, Any]], schema: set[str], method_key: str | None = None) -> float:
    if not programs:
        return 0.0
    ok = 0
    for program in programs:
        features = _program_features(program, method_key=method_key)
        if features and features.issubset(schema):
            ok += 1
    return float(ok / max(1, len(programs)))


def _baseline_schema_survival(programs: list[dict[str, Any]], schema: set[str], method_key: str) -> float:
    if not programs:
        return 0.0
    ok = 0
    for program in programs:
        features = _baseline_program_features(program, method_key)
        if features and features.issubset(schema):
            ok += 1
    return float(ok / max(1, len(programs)))


def _program_group_coverage(programs: list[dict[str, Any]]) -> int:
    groups: set[str] = set()
    for program in programs:
        groups.update(str(g) for g in program.get("mechanism_groups", []) or [] if str(g))
    return int(len(groups))


def _fmg_program_rule_sets(programs: list[dict[str, Any]]) -> dict[str, set[str]]:
    rule_sets: dict[str, set[str]] = {}
    for idx, program in enumerate(programs, start=1):
        pid = str(program.get("program_id") or f"fmg_program_{idx:03d}")
        rules = {str(rid) for rid in program.get("member_rule_ids", []) or [] if str(rid)}
        representative = str(program.get("representative_rule_id", "") or "")
        if representative:
            rules.add(representative)
        rule_sets[pid] = rules
    return rule_sets


def _fmg_firings_for_inputs(
    contrastive_inputs: list[dict[str, Any]],
    programs: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, float]]]:
    rule_sets = _fmg_program_rule_sets(programs)
    score_by_pid = {
        str(program.get("program_id") or f"fmg_program_{idx:03d}"): float(
            program.get("representative_score", 1.0) or 1.0
        )
        for idx, program in enumerate(programs, start=1)
    }
    firings: dict[str, dict[str, dict[str, float]]] = {}
    for episode in contrastive_inputs:
        episode_id = str(episode.get("episode_id", "") or "")
        episode_rules = {
            str(rule.get("rule_id", "") or "")
            for rule in episode.get("rules", []) or []
            if str(rule.get("rule_id", "") or "")
        }
        row: dict[str, dict[str, float]] = {}
        for pid, rules in rule_sets.items():
            if rules and episode_rules.intersection(rules):
                row[pid] = {"score": float(score_by_pid.get(pid, 1.0)), "method": "fmg_bridge"}
        firings[episode_id] = row
    return firings


def _fmg_split_payload(
    contrastive_inputs: list[dict[str, Any]],
    programs: list[dict[str, Any]],
    split_manifest: dict[str, Any],
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, list[int]], dict[str, Any]]:
    by_id = {str(ep.get("episode_id", "") or ""): ep for ep in contrastive_inputs}
    all_firings = _fmg_firings_for_inputs(contrastive_inputs, programs)
    split = split_manifest.get("split", {}) if isinstance(split_manifest, dict) else {}
    out = {"train": {}, "val": {}, "test": {}}
    labels = {"train": [], "val": [], "test": []}
    missing: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for split_name in ("train", "val", "test"):
        for eid in split.get(split_name, []) or []:
            eid = str(eid)
            episode = by_id.get(eid)
            if episode is None:
                missing[split_name].append(eid)
                continue
            out[split_name][eid] = all_firings.get(eid, {})
            labels[split_name].append(1 if str(episode.get("episode_type")) == "positive" else 0)
    return out, labels, {"missing_split_episode_ids": missing}


def _external_fmg_payload(
    contrastive_path: Path,
    programs: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, dict[str, float]]], list[int], list[str]]:
    inputs = _load_json(contrastive_path)
    firings = _fmg_firings_for_inputs(inputs, programs)
    labels = [1 if str(ep.get("episode_type")) == "positive" else 0 for ep in inputs]
    episode_ids = [str(ep.get("episode_id", "") or "") for ep in inputs]
    return firings, labels, episode_ids


def _records_for_episode_ids(dataset_dir: Path, episode_ids: list[str]) -> list[EpisodeRecord]:
    rows = load_episode_index(dataset_dir)
    row_by_id = {str(row.get("episode_id", "") or ""): row for row in rows}
    records: list[EpisodeRecord] = []
    for eid in episode_ids:
        row = row_by_id.get(str(eid))
        if row is None:
            continue
        stay_raw = row.get("stay_id")
        if stay_raw is None:
            continue
        try:
            stay_id = int(stay_raw)
        except (TypeError, ValueError):
            continue
        subject_raw = row.get("subject_id", stay_raw)
        try:
            subject_id = int(subject_raw)
        except (TypeError, ValueError):
            subject_id = stay_id
        data_path = dataset_dir / f"shock_episode_{eid}.npy"
        meta_path = dataset_dir / f"shock_episode_{eid}.json"
        mask_name = str(row.get("missing_mask_file") or f"shock_episode_{eid}_missing_mask.npy")
        mask_path = dataset_dir / mask_name
        if not data_path.exists() or not meta_path.exists() or not mask_path.exists():
            continue
        shape = row.get("shape", [0, 0])
        if not isinstance(shape, list) or len(shape) != 2:
            shape = [0, 0]
        records.append(
            EpisodeRecord(
                episode_id=str(eid),
                stay_id=stay_id,
                subject_id=subject_id,
                episode_type=str(row.get("episode_type", "") or "unknown"),
                data_path=data_path,
                meta_path=meta_path,
                mask_path=mask_path,
                feature_names=tuple(str(name) for name in row.get("feature_names", []) or []),
                shape=(int(shape[0]), int(shape[1])),
            )
        )
    return records


def _episode_dicts_from_records(records: list[EpisodeRecord]) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    for record in records:
        matrix = np.load(record.data_path).astype(float)
        mask = np.load(record.mask_path).astype(bool)
        feature_names = list(record.feature_names)
        event_seq = _extract_event_sequence(matrix, mask, feature_names, n_bins=4)
        flat_events: list[str] = []
        for t_events in event_seq:
            flat_events.extend(str(event) for event in t_events)
        episodes.append(
            {
                "episode_id": record.episode_id,
                "event_sequence": flat_events[:100],
                "matrix": matrix,
                "mask": mask,
                "feature_names": feature_names,
                "label": 1 if record.episode_type == "positive" else 0,
            }
        )
    return episodes


def _baseline_external_firings(
    programs: dict[str, dict[str, Any]],
    episodes: list[dict[str, Any]],
    method_key: str,
) -> tuple[dict[str, dict[str, dict[str, float]]], list[int]]:
    firings: dict[str, dict[str, dict[str, float]]] = {}
    labels: list[int] = []
    for episode in episodes:
        row: dict[str, dict[str, float]] = {}
        for pid, program in programs.items():
            fired, score = _program_fires(program, episode, method_key)
            if fired:
                row[str(pid)] = {"score": float(score), "method": method_key}
        firings[str(episode["episode_id"])] = row
        labels.append(int(episode["label"]))
    return firings, labels


def _transfer_pass(cohort_result: dict[str, Any]) -> bool:
    metrics = cohort_result.get("metrics", {}) or {}
    auprc = metrics.get("auprc")
    prevalence = cohort_result.get("positive_ratio")
    survival = float(cohort_result.get("firing_survival_at_k", 0.0) or 0.0)
    try:
        return bool(
            auprc is not None
            and prevalence is not None
            and math.isfinite(float(auprc))
            and math.isfinite(float(prevalence))
            and float(auprc) >= float(prevalence)
            and survival >= 0.5
        )
    except (TypeError, ValueError):
        return False


def _runtime_from_fmg_summary(summary: dict[str, Any]) -> float:
    stage_seconds = summary.get("stage_seconds")
    if isinstance(stage_seconds, dict):
        return float(sum(float(v) for v in stage_seconds.values() if v is not None))
    total = summary.get("total_stage_seconds")
    if total is not None:
        try:
            return float(total)
        except (TypeError, ValueError):
            pass
    total = 0.0
    for run in summary.get("runs", []) or []:
        for seconds in (run.get("timings", {}) or {}).values():
            total += float(seconds)
    return float(total)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build complete contract-quality evidence")
    parser.add_argument(
        "--discovery-bundle",
        default="artifacts/results/mimic_iv/comparator_discovery_v2/comparator_discovery_bundle.json",
    )
    parser.add_argument(
        "--execution-manifest",
        default="docs/experiments/icde_comparator_execution_manifest.json",
    )
    parser.add_argument(
        "--split-manifest",
        default="docs/experiments/icde_comparator_split_manifest.json",
    )
    parser.add_argument(
        "--fmg-summary",
        default="artifacts/results/mimic_iv/fmgbridge_contract_internal_v1/mimic_iv_summary.json",
    )
    parser.add_argument(
        "--fmg-contrastive-inputs",
        default="artifacts/results/mimic_iv/fmgbridge_contract_internal_v1/contrastive_inputs.json",
    )
    parser.add_argument("--eicu-input", default="data/processed/eicu")
    parser.add_argument("--hirid-input", default="data/processed/hirid_rebuild/hirid")
    parser.add_argument(
        "--eicu-contrastive-inputs",
        default="artifacts/results/mimic_iv/external_transfer_20260501_212313/external_eicu_v20_mid60/seed_31/contrastive_inputs.json",
    )
    parser.add_argument(
        "--hirid-contrastive-inputs",
        default="artifacts/results/mimic_iv/external_transfer_20260501_212313/external_hircid_mid60/seed_31/contrastive_inputs.json",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/results/mimic_iv/contract_quality_complete_v1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = _load_json(Path(args.execution_manifest))
    split_manifest = _load_json(Path(args.split_manifest))
    bundle = _load_json(Path(args.discovery_bundle))
    fmg_summary = _load_json(Path(args.fmg_summary))
    fmg_inputs = _load_json(Path(args.fmg_contrastive_inputs))

    external_specs = {
        "eICU": {
            "input_dir": Path(args.eicu_input),
            "contrastive_path": Path(args.eicu_contrastive_inputs),
        },
        "HiRID-ext": {
            "input_dir": Path(args.hirid_input),
            "contrastive_path": Path(args.hirid_contrastive_inputs),
        },
    }

    rows: list[dict[str, Any]] = []
    raw: dict[str, Any] = {"baseline": {}, "fmg_bridge": {}}

    # FMG-Bridge.
    fmg_programs = list(fmg_summary.get("contrastive_programs", []) or [])[: int(manifest.get("top_k", 10))]
    fmg_split_firings, fmg_labels, fmg_split_meta = _fmg_split_payload(
        fmg_inputs,
        fmg_programs,
        split_manifest,
    )
    fmg_fit = _fit_bridge_with_model(
        fmg_split_firings["train"],
        fmg_split_firings["val"],
        fmg_split_firings["test"],
        fmg_labels,
        manifest,
    )
    fmg_external: dict[str, Any] = {}
    for cohort_name, spec in external_specs.items():
        ext_firings, ext_labels, ext_ids = _external_fmg_payload(spec["contrastive_path"], fmg_programs)
        fmg_external[cohort_name] = _external_metrics(
            fmg_fit["model"],
            fmg_fit["feature_names"],
            ext_firings,
            ext_labels,
            manifest,
        )
        fmg_external[cohort_name]["episode_ids"] = ext_ids
    fmg_pass_count = sum(1 for value in fmg_external.values() if _transfer_pass(value))
    fmg_row = {
        "method": "FMG-Bridge",
        "bridge_auprc": fmg_fit["test_metrics"].get("auprc"),
        "red_at_10": _fmg_redundancy(fmg_programs),
        "coverage_at_10": _program_group_coverage(fmg_programs),
        "canonical_schema_survival_at_10": _schema_survival(fmg_programs, CANONICAL_18),
        "core_schema_survival_at_10": _schema_survival(fmg_programs, SHARED_CORE),
        "eicu_auprc": fmg_external["eICU"]["metrics"].get("auprc"),
        "hirid_auprc": fmg_external["HiRID-ext"]["metrics"].get("auprc"),
        "eicu_survival_at_10": fmg_external["eICU"]["firing_survival_at_k"],
        "hirid_survival_at_10": fmg_external["HiRID-ext"]["firing_survival_at_k"],
        "schema_survival_at_10": min(
            fmg_external["eICU"]["firing_survival_at_k"],
            fmg_external["HiRID-ext"]["firing_survival_at_k"],
        ),
        "transfer_pass": f"{fmg_pass_count}/2",
        "runtime_seconds": _runtime_from_fmg_summary(fmg_summary),
        "runtime_label": f"{_runtime_from_fmg_summary(fmg_summary):.3f} s @119 ep.",
        "internal_test_count": fmg_fit["test_count"],
        "bridge_dimension": fmg_fit["feature_count"],
    }
    rows.append(fmg_row)
    raw["fmg_bridge"] = {
        "fit": {k: v for k, v in fmg_fit.items() if k != "model"},
        "split_meta": fmg_split_meta,
        "external": fmg_external,
        "programs": fmg_programs,
    }

    # Classical discovery baselines.
    paper_rows = bundle.get("paper_rows", {})
    per_method = _split_firings_by_method(
        bundle.get("episode_level_firings", {}),
        expected_methods=set(METHODS.keys()),
    )
    redundancy = compute_redundancy_penalty(paper_rows)

    external_episode_cache: dict[str, list[dict[str, Any]]] = {}
    for cohort_name, spec in external_specs.items():
        ext_inputs = _load_json(spec["contrastive_path"])
        ids = [str(ep.get("episode_id", "") or "") for ep in ext_inputs]
        records = _records_for_episode_ids(spec["input_dir"], ids)
        external_episode_cache[cohort_name] = _episode_dicts_from_records(records)

    for method_key, paper_name in METHODS.items():
        method_start = time.perf_counter()
        mf = per_method.get(method_key, {})
        fit = _fit_bridge_with_model(
            mf.get("train", {}),
            mf.get("val", {}),
            mf.get("test", {}),
            bundle.get("labels", {"train": [], "val": [], "test": []}),
            manifest,
        )
        programs_dict = dict(paper_rows.get(paper_name, {}).get("programs", {}) or {})
        programs = list(programs_dict.values())[: int(manifest.get("top_k", 10))]
        external_results: dict[str, Any] = {}
        for cohort_name, episodes in external_episode_cache.items():
            ext_firings, ext_labels = _baseline_external_firings(programs_dict, episodes, method_key)
            external_results[cohort_name] = _external_metrics(
                fit["model"],
                fit["feature_names"],
                ext_firings,
                ext_labels,
                manifest,
            )
        pass_count = sum(1 for value in external_results.values() if _transfer_pass(value))
        runtime_seconds = time.perf_counter() - method_start
        red_top10 = redundancy.get(paper_name, {}).get("top10", {})
        row = {
            "method": paper_name,
            "bridge_auprc": fit["test_metrics"].get("auprc"),
            "red_at_10": red_top10.get("penalty"),
            "coverage_at_10": red_top10.get("unique_groups"),
            "canonical_schema_survival_at_10": _baseline_schema_survival(programs, CANONICAL_18, method_key),
            "core_schema_survival_at_10": _baseline_schema_survival(programs, SHARED_CORE, method_key),
            "eicu_auprc": external_results["eICU"]["metrics"].get("auprc"),
            "hirid_auprc": external_results["HiRID-ext"]["metrics"].get("auprc"),
            "eicu_survival_at_10": external_results["eICU"]["firing_survival_at_k"],
            "hirid_survival_at_10": external_results["HiRID-ext"]["firing_survival_at_k"],
            "schema_survival_at_10": min(
                external_results["eICU"]["firing_survival_at_k"],
                external_results["HiRID-ext"]["firing_survival_at_k"],
            ),
            "transfer_pass": f"{pass_count}/2",
            "runtime_seconds": runtime_seconds,
            "runtime_label": f"{runtime_seconds:.3f} s bridge+transfer",
            "internal_test_count": fit["test_count"],
            "bridge_dimension": fit["feature_count"],
        }
        rows.append(row)
        raw["baseline"][method_key] = {
            "fit": {k: v for k, v in fit.items() if k != "model"},
            "external": external_results,
            "program_count": len(programs_dict),
        }

    result = {
        "contract": {
            "audit_name": out_dir.name,
            "status": "complete_no_nr_main_table",
            "execution_manifest": str(args.execution_manifest),
            "split_manifest": str(args.split_manifest),
            "discovery_bundle": str(args.discovery_bundle),
            "fmg_summary": str(args.fmg_summary),
            "fmg_contrastive_inputs": str(args.fmg_contrastive_inputs),
            "external_cohorts": {
                name: {
                    "input_dir": str(spec["input_dir"]),
                    "contrastive_inputs": str(spec["contrastive_path"]),
                }
                for name, spec in external_specs.items()
            },
            "transfer_pass_definition": (
                "A cohort passes when the frozen bridge compiles without repair, "
                "at least half of its learned bridge coordinates fire externally, "
                "and external AUPRC is finite and no lower than external prevalence."
            ),
            "schema_survival_definition": (
                "Main-table schema_survival_at_10 is the minimum eICU/HiRID-ext "
                "fraction of frozen bridge coordinates with at least one external firing. "
                "canonical_schema_survival_at_10 and core_schema_survival_at_10 are also reported."
            ),
            "runtime_note": (
                "FMG runtime is mining-stage time from its internal summary. Baseline runtime is "
                "bridge fitting plus external firing in this runner; the source discovery bundle "
                "stores mined programs but not per-method wall-clock discovery time."
            ),
        },
        "rows": rows,
        "raw": raw,
        "summary": {
            "row_count": len(rows),
            "elapsed_seconds": float(time.perf_counter() - start),
            "contains_nr": False,
        },
    }

    out_path = out_dir / "contract_quality_summary.json"
    _write_json(out_path, result)
    print(f"[INFO] wrote {out_path}")
    for row in rows:
        print(
            "[ROW] "
            f"{row['method']}: AUPRC={row['bridge_auprc']:.3f} "
            f"eICU={row['eicu_auprc']:.3f} HiRID={row['hirid_auprc']:.3f} "
            f"surv={row['schema_survival_at_10']:.2f} pass={row['transfer_pass']}"
        )


if __name__ == "__main__":
    main()
