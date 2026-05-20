from scripts.run_fmgbridge_budget_scalability import _summarize


def test_summarize_budget_scalability_reports_gate_and_scaling():
    rows = [
        {
            "budget": 20,
            "overall_pass": True,
            "top5_unique_groups": 5,
            "top10_unique_groups": 7,
            "top5_score_min": 0.9,
            "candidate_pool_size": 100,
            "total_stage_seconds": 1.0,
        },
        {
            "budget": 40,
            "overall_pass": True,
            "top5_unique_groups": 6,
            "top10_unique_groups": 8,
            "top5_score_min": 0.85,
            "candidate_pool_size": 180,
            "total_stage_seconds": 1.8,
        },
    ]

    summary = _summarize(rows)

    assert summary["n_budget_points"] == 2
    assert summary["all_pass_proportion"] == 1.0
    assert summary["top5_unique_groups_min"] == 5
    assert summary["candidate_pool_size_max"] == 180
    assert summary["scaling"]["sublinear_stage_time_ratio_vs_budget"] is True
