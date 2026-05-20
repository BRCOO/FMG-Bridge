import json
from pathlib import Path


def test_split_manifest_uses_subject_id_grouping():
    manifest = json.loads(Path("docs/experiments/icde_comparator_split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["group_key"] == "subject_id"
    assert manifest["membership_unit"] == "episode_id"
    assert set(manifest["split"].keys()) >= {"train", "val", "test"}
    assert isinstance(manifest["split"]["train"], list)
    assert isinstance(manifest["split"]["val"], list)
    assert isinstance(manifest["split"]["test"], list)
