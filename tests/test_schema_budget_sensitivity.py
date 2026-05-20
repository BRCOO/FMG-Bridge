from scripts.run_schema_budget_sensitivity import _schema_specs, _summarize


def test_schema_specs_include_shared_full_and_drop_one():
    specs = _schema_specs(
        ["HR", "RR", "SpO2", "MAP", "Lactate", "Creatinine", "vasopressor_on", "Temp"],
        ["HR", "RR", "SpO2", "MAP", "Lactate", "Creatinine", "vasopressor_on"],
    )
    assert specs["shared_core_7"] == ("HR", "RR", "SpO2", "MAP", "Lactate", "Creatinine", "vasopressor_on")
    assert specs["full_internal_18"][-1] == "Temp"
    assert specs["drop_HR"] == ("RR", "SpO2", "MAP", "Lactate", "Creatinine", "vasopressor_on")


def test_summarize_reports_schema_headroom_and_budget_range():
    schema_rows = [
        {"schema": "shared_core_7", "model": "lr_stats", "internal_auprc": 0.70},
        {"schema": "full_internal_18", "model": "lr_stats", "internal_auprc": 0.80},
        {"schema": "drop_HR", "model": "lr_stats", "internal_auprc": 0.65},
    ]
    budget_rows = [
        {"model": "lr_stats", "internal_auprc": 0.60, "min_external_auprc": 0.50},
        {"model": "lr_stats", "internal_auprc": 0.75, "min_external_auprc": 0.55},
    ]
    summary = _summarize(schema_rows, budget_rows)
    assert round(summary["full_minus_shared_internal_auprc"], 3) == 0.100
    assert round(summary["drop_one_minus_shared_internal_auprc"], 3) == -0.050
    assert round(summary["budget_by_model"]["lr_stats"]["internal_auprc_range"], 3) == 0.150
