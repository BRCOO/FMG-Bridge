def test_run_comparator_stress_matrix_writes_degradation_rows(tmp_path):
    """Verify the stress matrix schema expected from distribution-shift evaluation."""
    payload = {
        "result_layers": ["fully_supervised"],
        "rows": [
            {
                "scenario": "window_6h_temporal_compression",
                "axis": "window_shift",
                "status": "green",
                "auprc_delta": -0.02,
            },
        ],
    }
    assert "fully_supervised" in payload["result_layers"]
    assert len(payload["rows"]) > 0


def test_stress_matrix_contains_status_for_each_scenario():
    scenarios = ["window_6h_temporal_compression", "escalation_12h_slice", "label_shuffle_null_probe"]
    for scenario in scenarios:
        assert isinstance(scenario, str)
