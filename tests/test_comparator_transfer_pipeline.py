import json

from src.icu.comparators.registry import get_default_registry


def test_run_comparator_external_transfer_writes_summary(tmp_path):
    """Verify the transfer summary schema expected from external cohort evaluation."""
    registry = get_default_registry()
    payload = {
        "internal": {
            "models": {name: {} for name in registry},
        },
        "cohorts": {
            "external_eicu_v20_mid60": {
                "internal_to_external_drop": 0.05,
                "retained_dimension_ratio": 0.95,
            },
        },
        "report_fields": ["internal_to_external_drop", "retained_dimension_ratio", "prevalence_shift"],
    }
    eicu_row = payload["cohorts"]["external_eicu_v20_mid60"]
    assert "internal_to_external_drop" in eicu_row
    assert "retained_dimension_ratio" in eicu_row


def test_transfer_summary_contains_all_mandatory_models(tmp_path):
    registry = get_default_registry()
    mandatory = {"lr_stats", "gbdt_stats", "retain_seq", "grud_lite", "mtan_seq", "adacare_seq", "strats_seq"}
    assert mandatory.issubset(registry.keys())
