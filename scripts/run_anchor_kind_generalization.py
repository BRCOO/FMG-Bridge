#!/usr/bin/env python3
"""Subtype generalization audit under the fixed FMG-Bridge protocol.

This experiment treats anchor_kind as an internal subtype shift:

    - mine FMG-Bridge programs on one anchor-kind source slice
    - fit the same frozen bridge on held-out source episodes
    - evaluate the fitted bridge on the opposite anchor-kind target slice

The goal is not to replace the external transfer evidence, but to add one
additional reuse setting beyond the original cohort mix while keeping the
same bridge logic and paper-facing strict profile.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonstationary_miner import NonStationaryRuleMiner
from scripts.run_mimic_experiment import (  # noqa: E402
    _default_miner_config,
    _episode_anchor_segments,
    _filter_episode_specs,
    _is_low_information_episode,
    _load_stay_specs,
    run_mimic_experiment,
)
from src.icu.comparators.bridge import (  # noqa: E402
    build_bridge_features,
    export_bridge_result,
    select_best_logistic_probe,
)
from src.icu.comparators.data_contract import EpisodeRecord, build_episode_records  # noqa: E402
from src.icu.comparators.mechanism_quality import compute_track_a_summary  # noqa: E402
from src.icu.shock_contrastive_miner import extract_rule_records  # noqa: E402


DEFAULT_INPUT_DIR = Path("data/processed/mimic-iv-full-cw3-gap0-real/mimic-iv")
DEFAULT_BRIDGE_MANIFEST = Path("docs/experiments/icde_comparator_execution_manifest.json")
DEFAULT_STRICT_PROFILE = Path("docs/experiments/strict_profile_icde_locked.json")
DEFAULT_OUTPUT_DIR = Path("artifacts/results/mimic_iv/anchor_kind_generalization_v1")


@dataclass(frozen=True)
class SampledEpisode:
    spec: dict[str, Any]
    record: EpisodeRecord
    contrastive_row: dict[str, Any]

    @property
    def episode_id(self) -> str:
        return str(self.record.episode_id)

    @property
    def subject_id(self) -> int:
        return int(self.record.subject_id)

    @property
    def episode_type(self) -> str:
        return str(self.record.episode_type)

    @property
    def label(self) -> int:
        return 1 if self.episode_type == "positive" else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run anchor-kind subtype generalization audit")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--bridge-manifest", default=str(DEFAULT_BRIDGE_MANIFEST))
    parser.add_argument("--strict-profile", default=str(DEFAULT_STRICT_PROFILE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--source-train-per-class", type=int, default=40)
    parser.add_argument("--source-val-per-class", type=int, default=10)
    parser.add_argument("--source-test-per-class", type=int, default=10)
    parser.add_argument("--target-test-per-class", type=int, default=30)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--n-bins", type=int, default=4)
    parser.add_argument("--min-core-observed-channels", type=int, default=2)
    parser.add_argument("--min-core-observed-points", type=int, default=6)
    parser.add_argument("--min-episode-timesteps", type=int, default=1)
    return parser.parse_args()


def _shuffle_copy(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    order = list(rows)
    rng.shuffle(order)
    return order


def _mine_contrastive_row(
    spec: dict[str, Any],
    record: EpisodeRecord,
    input_dir: Path,
    miner_config: dict[str, Any],
    min_core_observed_channels: int,
    min_core_observed_points: int,
    min_episode_timesteps: int,
) -> dict[str, Any] | None:
    matrix = np.load(record.data_path)
    if matrix.ndim != 2 or int(matrix.shape[0]) < max(1, int(min_episode_timesteps)):
        return None

    feature_meta = dict(spec)
    if record.mask_path.exists():
        feature_meta["missing_mask"] = np.load(record.mask_path)

    if _is_low_information_episode(
        feature_meta,
        min_core_observed_channels=int(min_core_observed_channels),
        min_core_observed_points=int(min_core_observed_points),
    ):
        return None

    miner = NonStationaryRuleMiner(**miner_config)
    result = miner.fit((matrix, feature_meta))
    return {
        "episode_id": record.episode_id,
        "episode_type": record.episode_type,
        "anchor_segments": _episode_anchor_segments(matrix, int(spec.get("resample_minutes", 60))),
        "rules": extract_rule_records(
            result["all_rules"],
            event_labels=result.get("event_labels", {}),
            feature_names=list(spec.get("feature_names", [])),
            n_bins=int(miner_config["n_bins"]),
            resample_minutes=int(spec.get("resample_minutes", 60)),
            motif_occurrences=result.get("motif_occurrences", {}),
            episode_length_steps=int(matrix.shape[0]),
        ),
    }


def _take_balanced_sample(
    specs: list[dict[str, Any]],
    record_lookup: dict[str, EpisodeRecord],
    input_dir: Path,
    miner_config: dict[str, Any],
    per_class: int,
    used_subjects: set[int],
    sampling_seed: int,
    min_core_observed_channels: int,
    min_core_observed_points: int,
    min_episode_timesteps: int,
) -> tuple[list[SampledEpisode], set[int]]:
    selected: list[SampledEpisode] = []
    updated_subjects = set(int(v) for v in used_subjects)
    quotas = {"positive": int(per_class), "control": int(per_class)}
    shuffled = _shuffle_copy(specs, seed=int(sampling_seed))

    for spec in shuffled:
        episode_type = str(spec.get("episode_type", "")).strip().lower()
        if episode_type not in quotas or quotas[episode_type] <= 0:
            continue
        episode_id = str(spec.get("episode_id", "")).strip()
        record = record_lookup.get(episode_id)
        if record is None:
            continue
        subject_id = int(record.subject_id)
        if subject_id in updated_subjects:
            continue
        contrastive_row = _mine_contrastive_row(
            spec=spec,
            record=record,
            input_dir=input_dir,
            miner_config=miner_config,
            min_core_observed_channels=min_core_observed_channels,
            min_core_observed_points=min_core_observed_points,
            min_episode_timesteps=min_episode_timesteps,
        )
        if contrastive_row is None:
            continue
        selected.append(SampledEpisode(spec=dict(spec), record=record, contrastive_row=contrastive_row))
        updated_subjects.add(subject_id)
        quotas[episode_type] -= 1
        if all(value <= 0 for value in quotas.values()):
            break

    if any(value > 0 for value in quotas.values()):
        raise RuntimeError(
            "could not sample enough valid episodes "
            f"(remaining quotas: {quotas}, selected={len(selected)})"
        )
    return selected, updated_subjects


def _labels_from_rows(rows: list[SampledEpisode]) -> list[int]:
    return [row.label for row in rows]


def _rows_to_cache(rows: list[SampledEpisode]) -> list[dict[str, Any]]:
    return [row.contrastive_row for row in rows]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _programs_to_bridge_rows(programs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for program in programs:
        pid = str(program.get("program_id", "")).strip()
        if not pid:
            continue
        members = [str(v) for v in program.get("member_rule_ids", []) if str(v).strip()]
        representative = str(program.get("representative_rule_id", "")).strip()
        if representative and representative not in members:
            members.append(representative)
        out[pid] = {
            "score": float(program.get("representative_score", program.get("mean_contrastive_score", 0.0)) or 0.0),
            "members": members,
            "antecedent": [str(v) for v in program.get("antecedent_features", [])],
            "consequent": [str(v) for v in program.get("consequent_features", [])],
            "raw": dict(program),
        }
    return out


def build_episode_program_firings(
    programs: dict[str, dict[str, Any]],
    rows: list[SampledEpisode],
) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        rule_ids = {
            str(rule.get("rule_id", "")).strip()
            for rule in row.contrastive_row.get("rules", [])
            if str(rule.get("rule_id", "")).strip()
        }
        episode_firings: dict[str, dict[str, float]] = {}
        if rule_ids:
            for pid, pdata in programs.items():
                members = [value for value in pdata.get("members", []) if value]
                if not members:
                    continue
                matched = sum(1 for mid in members if mid in rule_ids)
                if matched <= 0:
                    continue
                matched_fraction = float(matched) / float(len(members))
                episode_firings[pid] = {
                    "score": float(pdata.get("score", 0.0)) * matched_fraction,
                }
        out[row.episode_id] = episode_firings
    return out


def _paper_rows_from_programs(programs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "FMG-Bridge": {
            "programs": {
                pid: {
                    "antecedent": pdata.get("antecedent", []),
                    "consequent": pdata.get("consequent", []),
                    "score": pdata.get("score", 0.0),
                }
                for pid, pdata in programs.items()
            }
        }
    }


def _fit_bridge_once(
    train_firings: dict[str, Any],
    val_firings: dict[str, Any],
    test_firings: dict[str, Any],
    train_labels: list[int],
    val_labels: list[int],
    test_labels: list[int],
    bridge_manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    x_train, feature_names = build_bridge_features(train_firings, bridge_manifest)
    x_val, _ = build_bridge_features(val_firings, bridge_manifest, feature_names=feature_names)
    best = select_best_logistic_probe(
        x_train=np.asarray(x_train, dtype=float),
        y_train=np.asarray(train_labels, dtype=int),
        x_val=np.asarray(x_val, dtype=float),
        y_val=np.asarray(val_labels, dtype=int),
        c_grid=list(bridge_manifest.get("logistic_probe_grid", [0.01, 0.1, 1.0, 10.0])),
        metric=str(bridge_manifest.get("bridge_selection_metric", "auprc")),
    )
    internal = export_bridge_result(
        best=best,
        feature_names=feature_names,
        test_programs=test_firings,
        test_labels=np.asarray(test_labels, dtype=int),
        manifest=bridge_manifest,
    )
    return best, internal, feature_names


def _compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "contrastive_qc": dict(summary.get("contrastive_qc", {})),
        "actionability_bridge": dict(summary.get("actionability_bridge", {})),
        "algorithm_ready_gates": dict(summary.get("algorithm_ready_gates", {})),
        "contrastive_program_count": int(len(summary.get("contrastive_programs", []))),
        "contrastive_rule_count": int(len(summary.get("contrastive_rules", []))),
    }


def _run_direction(
    source_anchor: str,
    target_anchor: str,
    input_dir: Path,
    out_dir: Path,
    bridge_manifest: dict[str, Any],
    strict_profile: dict[str, Any],
    source_train_per_class: int,
    source_val_per_class: int,
    source_test_per_class: int,
    target_test_per_class: int,
    sampling_seed: int,
    n_bins: int,
    min_core_observed_channels: int,
    min_core_observed_points: int,
    min_episode_timesteps: int,
) -> dict[str, Any]:
    record_lookup = {
        record.episode_id: record
        for record in build_episode_records(input_dir, limit=0, episode_types=("positive", "control"))
    }
    specs = _load_stay_specs(input_dir)
    source_specs = _filter_episode_specs(specs, anchor_kind=source_anchor, window_hours=None)
    target_specs = _filter_episode_specs(specs, anchor_kind=target_anchor, window_hours=None)
    miner_config = dict(_default_miner_config())
    miner_config["n_bins"] = int(n_bins)

    direction_dir = out_dir / f"{source_anchor}_to_{target_anchor}"
    direction_dir.mkdir(parents=True, exist_ok=True)

    used_subjects: set[int] = set()
    source_train, used_subjects = _take_balanced_sample(
        specs=source_specs,
        record_lookup=record_lookup,
        input_dir=input_dir,
        miner_config=miner_config,
        per_class=int(source_train_per_class),
        used_subjects=used_subjects,
        sampling_seed=int(sampling_seed) + 11,
        min_core_observed_channels=min_core_observed_channels,
        min_core_observed_points=min_core_observed_points,
        min_episode_timesteps=min_episode_timesteps,
    )
    source_val, used_subjects = _take_balanced_sample(
        specs=source_specs,
        record_lookup=record_lookup,
        input_dir=input_dir,
        miner_config=miner_config,
        per_class=int(source_val_per_class),
        used_subjects=used_subjects,
        sampling_seed=int(sampling_seed) + 17,
        min_core_observed_channels=min_core_observed_channels,
        min_core_observed_points=min_core_observed_points,
        min_episode_timesteps=min_episode_timesteps,
    )
    source_test, used_subjects = _take_balanced_sample(
        specs=source_specs,
        record_lookup=record_lookup,
        input_dir=input_dir,
        miner_config=miner_config,
        per_class=int(source_test_per_class),
        used_subjects=used_subjects,
        sampling_seed=int(sampling_seed) + 23,
        min_core_observed_channels=min_core_observed_channels,
        min_core_observed_points=min_core_observed_points,
        min_episode_timesteps=min_episode_timesteps,
    )
    source_subjects = {row.subject_id for row in source_train + source_val + source_test}
    target_test, _ = _take_balanced_sample(
        specs=target_specs,
        record_lookup=record_lookup,
        input_dir=input_dir,
        miner_config=miner_config,
        per_class=int(target_test_per_class),
        used_subjects=source_subjects,
        sampling_seed=int(sampling_seed) + 31,
        min_core_observed_channels=min_core_observed_channels,
        min_core_observed_points=min_core_observed_points,
        min_episode_timesteps=min_episode_timesteps,
    )
    target_subjects = {row.subject_id for row in target_test}

    caches_dir = direction_dir / "caches"
    caches_dir.mkdir(parents=True, exist_ok=True)
    source_train_cache = caches_dir / "source_train_contrastive_inputs.json"
    source_val_cache = caches_dir / "source_val_contrastive_inputs.json"
    source_test_cache = caches_dir / "source_test_contrastive_inputs.json"
    target_test_cache = caches_dir / "target_test_contrastive_inputs.json"
    _write_json(source_train_cache, _rows_to_cache(source_train))
    _write_json(source_val_cache, _rows_to_cache(source_val))
    _write_json(source_test_cache, _rows_to_cache(source_test))
    _write_json(target_test_cache, _rows_to_cache(target_test))

    mining_out_dir = direction_dir / "source_train_mining"
    mining_summary = run_mimic_experiment(
        input_dir=input_dir,
        out_dir=mining_out_dir,
        limit=len(source_train),
        reuse_contrastive_inputs=source_train_cache,
        min_core_observed_channels=int(min_core_observed_channels),
        min_core_observed_points=int(min_core_observed_points),
        min_episode_timesteps=int(min_episode_timesteps),
        **strict_profile,
    )

    bridge_programs = _programs_to_bridge_rows(list(mining_summary.get("contrastive_programs", [])))
    source_train_firings = build_episode_program_firings(bridge_programs, source_train)
    source_val_firings = build_episode_program_firings(bridge_programs, source_val)
    source_test_firings = build_episode_program_firings(bridge_programs, source_test)
    target_test_firings = build_episode_program_firings(bridge_programs, target_test)

    best, internal_bridge, feature_names = _fit_bridge_once(
        train_firings=source_train_firings,
        val_firings=source_val_firings,
        test_firings=source_test_firings,
        train_labels=_labels_from_rows(source_train),
        val_labels=_labels_from_rows(source_val),
        test_labels=_labels_from_rows(source_test),
        bridge_manifest=bridge_manifest,
    )
    target_bridge = export_bridge_result(
        best=best,
        feature_names=feature_names,
        test_programs=target_test_firings,
        test_labels=np.asarray(_labels_from_rows(target_test), dtype=int),
        manifest=bridge_manifest,
    )

    internal_auprc = float(internal_bridge.get("test_metrics", {}).get("auprc", float("nan")))
    target_auprc = float(target_bridge.get("test_metrics", {}).get("auprc", float("nan")))
    auprc_drop = (
        float(internal_auprc - target_auprc)
        if np.isfinite(internal_auprc) and np.isfinite(target_auprc)
        else float("nan")
    )

    paper_rows = _paper_rows_from_programs(bridge_programs)
    source_track_a = compute_track_a_summary(
        {"test": source_test_firings},
        {"test": _labels_from_rows(source_test)},
        paper_rows,
        [row.record for row in source_test],
    )
    target_track_a = compute_track_a_summary(
        {"test": target_test_firings},
        {"test": _labels_from_rows(target_test)},
        paper_rows,
        [row.record for row in target_test],
    )

    result = {
        "direction": f"{source_anchor}_to_{target_anchor}",
        "source_anchor_kind": source_anchor,
        "target_anchor_kind": target_anchor,
        "sampling": {
            "source_train_count": len(source_train),
            "source_val_count": len(source_val),
            "source_test_count": len(source_test),
            "target_test_count": len(target_test),
            "source_subject_count": len(source_subjects),
            "target_subject_count": len(target_subjects),
            "subject_overlap": len(source_subjects & target_subjects),
            "source_episode_ids": [row.episode_id for row in source_train + source_val + source_test],
            "target_episode_ids": [row.episode_id for row in target_test],
        },
        "source_train_summary": _compact_summary(mining_summary),
        "bridge": {
            "selected_c": best.get("selected_c"),
            "best_validation_score": best.get("best_validation_score"),
            "feature_count": len(feature_names),
            "internal_test_metrics": internal_bridge.get("test_metrics", {}),
            "target_test_metrics": target_bridge.get("test_metrics", {}),
            "internal_to_target_auprc_drop": auprc_drop,
        },
        "mechanism_quality": {
            "source_test": source_track_a,
            "target_test": target_track_a,
        },
        "programs": {
            "count": len(bridge_programs),
            "top_program_ids": list(bridge_programs.keys())[:10],
        },
        "artifacts": {
            "source_train_cache": str(source_train_cache),
            "source_val_cache": str(source_val_cache),
            "source_test_cache": str(source_test_cache),
            "target_test_cache": str(target_test_cache),
            "source_train_summary_path": str(mining_out_dir / "mimic_iv_summary.json"),
        },
    }
    _write_json(direction_dir / "anchor_kind_generalization_direction.json", result)
    return result


def _build_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# QUALITY CHECK - anchor-kind subtype generalization",
        "",
        "## Scope",
        "- This audit tests whether FMG-Bridge discovered on one MIMIC anchor subtype can survive a fixed frozen bridge on the opposite anchor subtype.",
        "- The bridge logic and strict mining profile are unchanged from the main ICDM evidence stack.",
        "",
        "## Direction Summary",
        "| Direction | Internal AUPRC | Target AUPRC | Drop | Program Count | Subject Overlap |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.get("runs", []):
        bridge = row.get("bridge", {})
        sampling = row.get("sampling", {})
        lines.append(
            "| {direction} | {internal:.3f} | {target:.3f} | {drop:.3f} | {count} | {overlap} |".format(
                direction=row.get("direction", "-"),
                internal=float(bridge.get("internal_test_metrics", {}).get("auprc", float("nan"))),
                target=float(bridge.get("target_test_metrics", {}).get("auprc", float("nan"))),
                drop=float(bridge.get("internal_to_target_auprc_drop", float("nan"))),
                count=int(row.get("programs", {}).get("count", 0)),
                overlap=int(sampling.get("subject_overlap", 0)),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- Smaller subtype-transfer drop indicates that the mined mechanism set survives a within-cohort anchor shift under the same frozen bridge.",
            "- The target-side Track A block shows whether the transferred mechanism set still yields non-collapsed held-out anchor lift and rank stability after the subtype shift.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bridge_manifest = json.loads(Path(args.bridge_manifest).read_text(encoding="utf-8-sig"))
    strict_profile = json.loads(Path(args.strict_profile).read_text(encoding="utf-8-sig"))

    runs = []
    directions = [("escalation", "initiation"), ("initiation", "escalation")]
    for source_anchor, target_anchor in directions:
        runs.append(
            _run_direction(
                source_anchor=source_anchor,
                target_anchor=target_anchor,
                input_dir=input_dir,
                out_dir=out_dir,
                bridge_manifest=bridge_manifest,
                strict_profile=strict_profile,
                source_train_per_class=int(args.source_train_per_class),
                source_val_per_class=int(args.source_val_per_class),
                source_test_per_class=int(args.source_test_per_class),
                target_test_per_class=int(args.target_test_per_class),
                sampling_seed=int(args.sampling_seed),
                n_bins=int(args.n_bins),
                min_core_observed_channels=int(args.min_core_observed_channels),
                min_core_observed_points=int(args.min_core_observed_points),
                min_episode_timesteps=int(args.min_episode_timesteps),
            )
        )

    summary = {
        "experiment": "anchor_kind_subtype_generalization",
        "input_dir": str(input_dir),
        "bridge_manifest": str(Path(args.bridge_manifest)),
        "strict_profile": str(Path(args.strict_profile)),
        "sample_config": {
            "source_train_per_class": int(args.source_train_per_class),
            "source_val_per_class": int(args.source_val_per_class),
            "source_test_per_class": int(args.source_test_per_class),
            "target_test_per_class": int(args.target_test_per_class),
            "sampling_seed": int(args.sampling_seed),
        },
        "runs": runs,
    }
    summary_path = out_dir / "anchor_kind_generalization_summary.json"
    report_path = out_dir / "QUALITY_CHECK_anchor_kind_generalization.md"
    _write_json(summary_path, summary)
    report_path.write_text(_build_markdown_report(summary), encoding="utf-8")
    print(f"[INFO] Anchor-kind subtype generalization written to {summary_path}")
    print(f"[INFO] Report written to {report_path}")


if __name__ == "__main__":
    main()
