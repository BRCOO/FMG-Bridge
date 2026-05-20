#!/usr/bin/env python3
"""Profile event-store and anchor-index loading at a larger episode count.

This runner is intentionally narrower than full FMG-Bridge mining.  It loads a
bounded prefix of processed episode metadata, verifies the matrix/missing-mask
files, and reports sparse event-store statistics that can be used as completed
systems evidence without claiming full candidate-mining throughput.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "processed" / "mimic-iv-full-cw3-gap0-real" / "mimic-iv"
DEFAULT_OUT = ROOT / "artifacts" / "results" / "mimic_iv" / "event_store_profiler_v1" / "event_store_5k_summary.json"


def _iter_index_rows(index_path: Path, limit: int) -> Iterator[dict[str, Any]]:
    """Stream rows from a JSON array without materializing the full index."""
    decoder = json.JSONDecoder()
    emitted = 0
    buffer = ""
    started = False

    with index_path.open("r", encoding="utf-8-sig") as handle:
        while emitted < limit:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            buffer += chunk
            while emitted < limit:
                text = buffer.lstrip()
                if not started:
                    if not text:
                        buffer = text
                        break
                    if text[0] != "[":
                        raise ValueError(f"expected JSON array in {index_path}")
                    text = text[1:].lstrip()
                    started = True
                if not text:
                    buffer = text
                    break
                if text[0] == "]":
                    return
                if text[0] == ",":
                    text = text[1:].lstrip()
                try:
                    row, idx = decoder.raw_decode(text)
                except json.JSONDecodeError:
                    buffer = text
                    break
                if isinstance(row, dict):
                    emitted += 1
                    yield row
                buffer = text[idx:]


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def profile_event_store(input_dir: Path, limit: int) -> dict[str, Any]:
    input_dir = Path(input_dir)
    index_path = input_dir / "shock_episode_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"shock_episode_index.json not found: {index_path}")

    tracemalloc.start()
    start = time.perf_counter()

    patients: set[int] = set()
    stays: set[int] = set()
    features: set[str] = set()
    anchor_kinds: Counter[str] = Counter()
    episode_types: Counter[str] = Counter()
    shape_rows: Counter[int] = Counter()

    loaded = 0
    skipped_missing_files = 0
    matrix_cells = 0
    observed_cells = 0
    missing_cells = 0
    mask_bytes = 0
    matrix_bytes = 0

    for row in _iter_index_rows(index_path, int(limit)):
        episode_id = str(row.get("episode_id", "")).strip()
        if not episode_id:
            continue
        data_path = input_dir / f"shock_episode_{episode_id}.npy"
        mask_path = input_dir / str(row.get("missing_mask_file") or f"shock_episode_{episode_id}_missing_mask.npy")
        meta_path = input_dir / f"shock_episode_{episode_id}.json"
        if not data_path.exists() or not mask_path.exists() or not meta_path.exists():
            skipped_missing_files += 1
            continue

        matrix = np.load(data_path, mmap_mode="r")
        mask = np.load(mask_path, mmap_mode="r")
        if tuple(matrix.shape) != tuple(mask.shape):
            raise ValueError(f"shape mismatch for {episode_id}: {matrix.shape} vs {mask.shape}")

        loaded += 1
        cells = int(np.prod(matrix.shape))
        observed = int(np.count_nonzero(~np.asarray(mask, dtype=bool)))
        matrix_cells += cells
        observed_cells += observed
        missing_cells += cells - observed
        matrix_bytes += int(data_path.stat().st_size)
        mask_bytes += int(mask_path.stat().st_size)
        shape_rows[int(matrix.shape[0])] += 1

        subject_id = _safe_int(row.get("subject_id"), default=-1)
        stay_id = _safe_int(row.get("stay_id"), default=-1)
        if subject_id >= 0:
            patients.add(subject_id)
        if stay_id >= 0:
            stays.add(stay_id)
        for feature in row.get("feature_names", []) or []:
            features.add(str(feature))
        anchor_kinds[str(row.get("anchor_kind") or "unknown")] += 1
        episode_types[str(row.get("episode_type") or "unknown")] += 1

        if loaded >= int(limit):
            break

    elapsed = time.perf_counter() - start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    density = float(observed_cells / matrix_cells) if matrix_cells else 0.0
    return {
        "contract": {
            "audit_name": "event_store_profiler_v1",
            "input": str(input_dir),
            "limit": int(limit),
            "scope": "event_store_anchor_index_profiler_not_full_candidate_mining",
            "definition": "Observed events are non-missing matrix cells after loading each processed episode and its missing-mask file.",
        },
        "row": {
            "episodes": int(loaded),
            "patients": int(len(patients)),
            "stays": int(len(stays)),
            "anchors": int(sum(anchor_kinds.values())),
            "features": int(len(features)),
            "observed_events": int(observed_cells),
            "matrix_cells": int(matrix_cells),
            "missing_cells": int(missing_cells),
            "firing_matrix_density_proxy": float(density),
            "load_seconds": float(elapsed),
            "peak_memory_mb": float(peak_bytes / (1024 * 1024)),
            "matrix_file_mb": float(matrix_bytes / (1024 * 1024)),
            "mask_file_mb": float(mask_bytes / (1024 * 1024)),
            "skipped_missing_files": int(skipped_missing_files),
            "episode_type_counts": dict(episode_types),
            "anchor_kind_counts": dict(anchor_kinds),
            "time_steps_distribution": {str(k): int(v) for k, v in sorted(shape_rows.items())},
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    payload = profile_event_store(args.input, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["row"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
