import json
from pathlib import Path

import numpy as np

from src.icu.comparators.data_contract import (
    build_episode_records,
    build_split_manifest,
    split_episode_records,
    write_split_manifest,
)


def _write_episode_artifacts(base_dir: Path, episode_id: str, stay_id: int, episode_type: str) -> dict:
    feature_names = [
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
    ]
    arr = np.full((13, 18), fill_value=float(stay_id % 7), dtype=float)
    np.save(base_dir / f"shock_episode_{episode_id}.npy", arr)
    np.save(base_dir / f"shock_episode_{episode_id}_missing_mask.npy", np.zeros((13, 18), dtype=bool))
    meta = {
        "feature_names": feature_names,
        "shape": [13, 18],
        "episode_id": episode_id,
        "episode_type": episode_type,
        "stay_id": stay_id,
        "missing_mask_file": f"shock_episode_{episode_id}_missing_mask.npy",
    }
    (base_dir / f"shock_episode_{episode_id}.json").write_text(__import__("json").dumps(meta), encoding="utf-8")
    return meta


def _build_tiny_processed_dataset(root: Path) -> Path:
    dataset_dir = root / "processed"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.append(_write_episode_artifacts(dataset_dir, "synthetic_a_t1_positive", 1, "positive"))
    rows.append(_write_episode_artifacts(dataset_dir, "synthetic_a_t2_control", 1, "control"))
    rows.append(_write_episode_artifacts(dataset_dir, "synthetic_b_t1_positive", 2, "positive"))
    rows.append(_write_episode_artifacts(dataset_dir, "synthetic_b_t2_control", 2, "control"))
    rows.append(_write_episode_artifacts(dataset_dir, "synthetic_c_t1_positive", 3, "positive"))
    rows.append(_write_episode_artifacts(dataset_dir, "synthetic_c_t2_control", 3, "control"))
    (dataset_dir / "shock_episode_index.json").write_text(__import__("json").dumps(rows), encoding="utf-8")
    return dataset_dir


def _build_medium_processed_dataset(root: Path, stay_count: int = 14) -> Path:
    dataset_dir = root / "processed_medium"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for stay_idx in range(stay_count):
        stay_id = stay_idx + 1
        rows.append(_write_episode_artifacts(dataset_dir, f"synthetic_{stay_id}_t1_positive", stay_id, "positive"))
        rows.append(_write_episode_artifacts(dataset_dir, f"synthetic_{stay_id}_t2_control", stay_id, "control"))
    (dataset_dir / "shock_episode_index.json").write_text(__import__("json").dumps(rows), encoding="utf-8")
    return dataset_dir


def test_build_episode_records_reads_index_and_paths(tmp_path):
    dataset_dir = _build_tiny_processed_dataset(tmp_path)

    records = build_episode_records(dataset_dir)

    assert len(records) == 6
    assert {r.episode_type for r in records} == {"positive", "control"}
    assert all(r.data_path.exists() for r in records)
    assert all(r.mask_path.exists() for r in records)


def test_split_episode_records_is_deterministic(tmp_path):
    dataset_dir = _build_tiny_processed_dataset(tmp_path)
    records = build_episode_records(dataset_dir)

    split_a = split_episode_records(records, seed=7)
    split_b = split_episode_records(records, seed=7)

    assert split_a == split_b


def test_split_episode_records_has_no_stay_leakage(tmp_path):
    dataset_dir = _build_tiny_processed_dataset(tmp_path)
    records = build_episode_records(dataset_dir)

    split = split_episode_records(records, seed=42)
    id_to_stay = {r.episode_id: r.stay_id for r in records}
    train_stays = {id_to_stay[eid] for eid in split["train"]}
    val_stays = {id_to_stay[eid] for eid in split["val"]}
    test_stays = {id_to_stay[eid] for eid in split["test"]}

    assert train_stays.isdisjoint(val_stays)
    assert train_stays.isdisjoint(test_stays)
    assert val_stays.isdisjoint(test_stays)


def test_write_split_manifest_round_trip(tmp_path):
    dataset_dir = _build_tiny_processed_dataset(tmp_path)
    records = build_episode_records(dataset_dir)
    split = split_episode_records(records, seed=11)

    manifest = build_split_manifest(
        dataset_name="tiny",
        dataset_dir=dataset_dir,
        split=split,
        seed=11,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
    )
    out_path = tmp_path / "split_manifest.json"
    write_split_manifest(manifest, out_path)

    loaded = __import__("json").loads(out_path.read_text(encoding="utf-8"))
    assert loaded["dataset_name"] == "tiny"
    assert loaded["split"]["seed"] == 11
    assert loaded["counts"]["episodes_total"] == 6


def test_split_episode_records_targets_episode_balance(tmp_path):
    dataset_dir = _build_tiny_processed_dataset(tmp_path)
    records = build_episode_records(dataset_dir)

    split = split_episode_records(records, seed=9, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)

    counts = {name: len(ids) for name, ids in split.items()}
    assert counts["train"] >= 2
    assert counts["val"] >= 1
    assert counts["test"] >= 1
    assert abs(counts["train"] - 3) <= 2


def test_split_episode_records_preserves_class_coverage_when_possible(tmp_path):
    eicu_root = tmp_path / "processed"
    eicu_root.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_a_t1_positive", 1, "positive"))
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_a_t2_control", 1, "control"))
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_b_t1_positive", 2, "positive"))
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_b_t2_control", 2, "control"))
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_c_t1_positive", 3, "positive"))
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_c_t2_control", 3, "control"))
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_d_t1_positive", 4, "positive"))
    rows.append(_write_episode_artifacts(eicu_root, "synthetic_ext_d_t2_control", 4, "control"))
    (eicu_root / "shock_episode_index.json").write_text(__import__("json").dumps(rows), encoding="utf-8")

    records = build_episode_records(eicu_root)
    split = split_episode_records(records, seed=12, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    id_to_type = {r.episode_id: r.episode_type for r in records}

    for name in ("train", "val", "test"):
        types = {id_to_type[eid] for eid in split[name]}
        assert "positive" in types
        assert "control" in types


def test_split_episode_records_changes_with_seed_on_medium_dataset(tmp_path):
    dataset_dir = _build_medium_processed_dataset(tmp_path, stay_count=16)
    records = build_episode_records(dataset_dir)

    split_a = split_episode_records(records, seed=13, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2)
    split_b = split_episode_records(records, seed=47, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2)

    assert split_a != split_b


def test_icde_split_manifest_has_explicit_membership_lists():
    payload = json.loads(Path("docs/experiments/icde_comparator_split_manifest.json").read_text(encoding="utf-8"))
    assert payload["group_key"] == "subject_id"
    assert payload["membership_unit"] == "episode_id"
    assert "split" not in payload
    assert payload["counts"]["episodes_total"] == 500
    assert payload["reconstruction"]["requires_local_data"] is True
