import json
from pathlib import Path


def test_icde_comparator_execution_manifest_has_required_keys():
    path = Path("docs/experiments/icde_comparator_execution_manifest.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    required = {
        "top_k",
        "bridge_encoding",
        "logistic_probe_grid",
        "bridge_selection_metric",
        "bridge_selection_rule",
        "calibration_method",
        "time_discretization",
        "gap_rule",
        "candidate_budget_cap",
        "mining_contract_name",
        "internal_input_dir",
        "external_cohort_configs",
        "seed_panel",
        "stress_profile",
        "split_manifest_name",
        "transfer_manifest_name",
    }
    assert required.issubset(payload.keys())


def test_hirid_transfer_config_has_at_least_two_external_cohorts():
    path = Path("docs/experiments/external_transfer_cohorts.hirid.mid60.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    cohorts = payload.get("cohorts", [])

    assert len(cohorts) >= 2
    names = {str(row.get("name", "")).strip() for row in cohorts}
    assert "external_eicu_v20_mid60" in names
    assert "external_hirid_mid60" in names


def test_hircid_transfer_config_has_expected_cohorts_and_paths():
    path = Path("docs/experiments/external_transfer_cohorts.hircid.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    cohorts = payload.get("cohorts", [])

    assert len(cohorts) >= 2
    by_name = {str(row.get("name", "")).strip(): row for row in cohorts}
    assert "external_eicu_v20_mid60" in by_name
    assert "external_hircid_mid60" in by_name

    eicu_input = str(by_name["external_eicu_v20_mid60"].get("input", "")).strip()
    hircid_input = str(by_name["external_hircid_mid60"].get("input", "")).strip()
    assert eicu_input
    assert hircid_input
    assert Path(eicu_input).exists()
    assert Path(hircid_input).exists()
    assert (Path(hircid_input) / "shock_episode_index.json").exists()


def test_hircid_only_transfer_config_points_to_valid_dataset():
    path = Path("docs/experiments/external_transfer_cohorts.hircid_only.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    cohorts = payload.get("cohorts", [])

    assert len(cohorts) == 1
    row = cohorts[0]
    assert str(row.get("name", "")).strip() == "external_hircid_mid60"
    input_dir = Path(str(row.get("input", "")).strip())
    assert input_dir.exists()
    assert (input_dir / "shock_episode_index.json").exists()


def test_locked_profile_freezes_mechanism_grouping_and_score_stability():
    path = Path("docs/experiments/strict_profile_icde_locked.json")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))

    assert payload["program_mechanism_group_mode"] == "coarse_plus_feature"
    assert payload["program_mechanism_feature_score_floor_ratio"] == 0.85
    assert payload["program_score_calibration_mode"] == "none"
    assert payload["program_support_confidence_weight"] == 0.0


def test_reproducibility_bundle_defaults_match_locked_profile_score_stability():
    script = Path("scripts/run_reproducibility_bundle.ps1").read_text(encoding="utf-8")

    assert '[string]$ProgramMechanismGroupMode = "coarse_plus_feature"' in script
    assert '[double]$ProgramMechanismFeatureScoreFloorRatio = 0.85' in script
    assert '[string]$ProgramScoreCalibrationMode = "none"' in script
    assert '[double]$ProgramSupportConfidenceWeight = 0.0' in script
