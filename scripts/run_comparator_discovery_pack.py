#!/usr/bin/env python3
"""Run the comparator discovery pack.

Loads real episode data from the MIMIC input directory, extracts event
sequences via binarization, runs each mining baseline, and persists an
episode-level firing bundle consumed by the frozen bridge evaluator.

Outputs:
    - comparator_discovery_summary.json: per-method discovery results
    - comparator_discovery_bundle.json: episode-level firing map + labels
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

from src.icu.comparators.data_contract import (
    build_episode_records,
    load_or_build_split,
    load_split_manifest,
)
from src.icu.comparators.mining_contract import load_mining_contract
from src.icu.comparators.run_prefixspan import run_prefixspan_baseline
from src.icu.comparators.run_rulegrowth import run_rulegrowth_baseline
from src.icu.comparators.run_matrix_profile import run_matrix_profile_baseline
from src.icu.comparators.run_shapelet import run_shapelet_baseline
from src.icu.comparators.subsequence_utils import (
    contains_subsequence,
    rule_fires,
    min_window_distance,
    min_window_distance_raw,
    impute_series,
)


def _extract_event_sequence(
    matrix: np.ndarray,
    missing_mask: np.ndarray,
    feature_names: list[str],
    n_bins: int = 4,
) -> list[list[str]]:
    """Discretize a continuous time series into event tokens.

    Each timestep: for each feature, assign a bin (level_0..level_{n_bins-1})
    based on quantile thresholds. Also emit change events (up/down).
    """
    T, D = matrix.shape
    events: list[list[str]] = [[] for _ in range(T)]

    for d in range(D):
        series = matrix[:, d]
        mask = missing_mask[:, d]
        observed = ~mask

        if observed.sum() < 2:
            continue

        obs_values = series[observed]
        # Simple uniform binning
        bins = np.linspace(float(obs_values.min()), float(obs_values.max()), n_bins + 1)
        bins[-1] += 1e-6  # ensure max value is included

        prev_bin = -1
        for t in range(T):
            if mask[t]:
                prev_bin = -1
                continue

            val = float(series[t])
            bin_idx = int(np.digitize(val, bins, right=False)) - 1
            bin_idx = max(0, min(n_bins - 1, bin_idx))
            events[t].append(f"{feature_names[d]}:level_{bin_idx}")

            if prev_bin >= 0:
                if bin_idx > prev_bin:
                    events[t].append(f"{feature_names[d]}:up")
                elif bin_idx < prev_bin:
                    events[t].append(f"{feature_names[d]}:down")
            prev_bin = bin_idx

    return events


def _build_episode_dicts(
    records: list,
    split: dict[str, list[str]],
    n_bins: int = 4,
) -> tuple[list[dict], dict[str, list[str]], dict[str, list[int]]]:
    """Build episode dicts with event sequences from raw records.

    Returns:
        episodes: list of dicts with episode_id, event_sequence, values, label
        program_to_episodes: mapping from program_id to list of episode_ids
        episode_labels: mapping from episode_id to label (0/1)
    """
    episodes: list[dict] = []
    episode_labels: dict[str, int] = {}
    program_to_episodes: dict[str, list[str]] = {}

    for record in records:
        matrix = np.load(record.data_path).astype(float)
        mask = np.load(record.mask_path).astype(bool)
        feature_names = list(record.feature_names)
        label = 1 if record.episode_type == "positive" else 0

        event_seq = _extract_event_sequence(matrix, mask, feature_names, n_bins=n_bins)

        flat_events = []
        for t_events in event_seq:
            flat_events.extend(t_events)

        episodes.append({
            "episode_id": record.episode_id,
            "event_sequence": flat_events[:100],  # cap sequence length
            "matrix": matrix,
            "mask": mask,
            "feature_names": feature_names,
            "label": label,
        })
        episode_labels[record.episode_id] = label

    return episodes, program_to_episodes, episode_labels


def _program_fires(program: dict, episode: dict, method_name: str) -> tuple[bool, float]:
    """Return whether a discovered program fires on an episode and its firing score."""
    base_score = float(program.get("score", 0))
    if base_score <= 0.0:
        return False, 0.0

    if method_name == "prefixspan":
        events = [str(v) for v in program.get("events", [])]
        fired = contains_subsequence(episode.get("event_sequence", []), events)
        return fired, base_score if fired else 0.0

    if method_name == "rulegrowth":
        antecedent = [str(v) for v in program.get("antecedent", [])]
        consequent = [str(v) for v in program.get("consequent", [])]
        fired = rule_fires(episode.get("event_sequence", []), antecedent, consequent)
        return fired, base_score if fired else 0.0

    if method_name in {"matrix_profile", "shapelet"}:
        matrix = np.asarray(episode.get("matrix"))
        mask = np.asarray(episode.get("mask"))
        feature_index = int(program.get("feature_index", -1))
        template = np.asarray(program.get("template", []), dtype=float)
        if matrix.ndim != 2 or feature_index < 0 or feature_index >= matrix.shape[1] or template.size == 0:
            return False, 0.0
        series = impute_series(matrix[:, feature_index], mask[:, feature_index] if mask.ndim == 2 else None)
        distance = min_window_distance(series, template)
        if method_name == "matrix_profile":
            threshold = float(program.get("distance_threshold", float("inf")))
            fired = bool(np.isfinite(distance) and distance <= threshold)
            score = base_score * max(0.0, 1.0 - distance / max(threshold, 1e-6)) if fired else 0.0
            return fired, float(score)
        if method_name == "shapelet":
            distance = min_window_distance_raw(series, template)
        threshold = float(program.get("threshold", float("inf")))
        fired = bool(np.isfinite(distance) and distance <= threshold)
        score = base_score * max(0.0, 1.0 - distance / max(threshold, 1e-6)) if fired else 0.0
        return fired, float(score)

    return False, 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run comparator discovery pack")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--execution-manifest", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--limit", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    execution_manifest = json.loads(Path(args.execution_manifest).read_text(encoding="utf-8"))
    split_manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    mining_contract_path = Path(args.execution_manifest).parent / execution_manifest.get(
        "mining_contract_name", "icde_mining_contract.json"
    )
    contract = load_mining_contract(mining_contract_path)

    # Load real episode records from the MIMIC input directory
    records = build_episode_records(
        Path(args.input_dir),
        limit=int(args.limit),
        episode_types=("positive", "control"),
    )

    if not records:
        print("[WARN] No episode records loaded; writing empty discovery bundle.")
        empty_bundle = {
            "paper_rows": {},
            "split_provenance": split_manifest,
            "episode_level_firings": {"train": {}, "val": {}, "test": {}},
            "labels": {"train": [], "val": [], "test": []},
        }
        (out_dir / "comparator_discovery_summary.json").write_text(
            json.dumps(
                {"prefixspan": {}, "rulegrowth": {}, "matrix_profile": {}, "shapelet": {}},
                indent=2,
            ),
            encoding="utf-8",
        )
        (out_dir / "comparator_discovery_bundle.json").write_text(
            json.dumps(empty_bundle, indent=2), encoding="utf-8"
        )
        print(f"[INFO] Empty discovery pack written to {out_dir}")
        return

    # Use the frozen split from the manifest
    split = split_manifest.get("split", {})
    train_ids = set(split.get("train", []))
    val_ids = set(split.get("val", []))
    test_ids = set(split.get("test", []))

    # Build episode dicts with event sequences
    episodes, _, episode_labels = _build_episode_dicts(records, split, n_bins=4)

    # Separate episodes by split
    train_episodes = [ep for ep in episodes if ep["episode_id"] in train_ids]
    val_episodes = [ep for ep in episodes if ep["episode_id"] in val_ids]
    test_episodes = [ep for ep in episodes if ep["episode_id"] in test_ids]

    if not train_episodes:
        print("[WARN] No training episodes in split; using all episodes for mining.")
        train_episodes = episodes

    # Run the three mining baselines on the training episodes
    discovery = {
        "prefixspan": run_prefixspan_baseline(train_episodes, contract),
        "rulegrowth": run_rulegrowth_baseline(train_episodes, contract),
        "matrix_profile": run_matrix_profile_baseline(train_episodes, contract),
        "shapelet": run_shapelet_baseline(train_episodes, contract),
    }

    # Write per-method summary
    (out_dir / "comparator_discovery_summary.json").write_text(
        json.dumps(discovery, indent=2), encoding="utf-8"
    )

    # Build episode-level firing map for the bridge
    # For each method, check which programs fire on each episode
    episode_level_firings: dict[str, dict[str, dict[str, float]]] = {
        "train": {}, "val": {}, "test": {}
    }

    all_episode_ids = {
        "train": [ep["episode_id"] for ep in train_episodes],
        "val": [ep["episode_id"] for ep in val_episodes],
        "test": [ep["episode_id"] for ep in test_episodes],
    }

    episode_lookup = {ep["episode_id"]: ep for ep in episodes}
    for split_name, eids in all_episode_ids.items():
        for eid in eids:
            episode_level_firings[split_name][eid] = {}
            episode_obj = episode_lookup.get(eid)
            if episode_obj is None:
                continue
            for method_name, method_result in discovery.items():
                programs = method_result.get("programs", {})
                for pid, pdata in programs.items():
                    fired, firing_score = _program_fires(pdata, episode_obj, method_name)
                    if not fired:
                        continue
                    episode_level_firings[split_name][eid][pid] = {
                        "score": float(firing_score),
                        "method": method_name,
                    }

    # Build labels
    labels: dict[str, list[int]] = {
        "train": [episode_labels.get(eid, 0) for eid in all_episode_ids["train"]],
        "val": [episode_labels.get(eid, 0) for eid in all_episode_ids["val"]],
        "test": [episode_labels.get(eid, 0) for eid in all_episode_ids["test"]],
    }

    bundle = {
        "paper_rows": {
            "PrefixSpan": discovery["prefixspan"],
            "RuleGrowth": discovery["rulegrowth"],
            "Matrix Profile": discovery["matrix_profile"],
            "Shapelet": discovery["shapelet"],
        },
        "split_provenance": split_manifest,
        "program_ids": list({
            pid for method_result in discovery.values()
            for pid in method_result.get("programs", {})
        }),
        "episode_level_firings": episode_level_firings,
        "labels": labels,
    }

    (out_dir / "comparator_discovery_bundle.json").write_text(
        json.dumps(bundle, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Discovery pack written to {out_dir}")
    print(f"[INFO]   episodes: train={len(train_episodes)}, "
          f"val={len(val_episodes)}, test={len(test_episodes)}")
    print(f"[INFO]   methods: {', '.join(discovery.keys())}")


if __name__ == "__main__":
    main()
