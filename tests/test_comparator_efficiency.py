from src.icu.comparators.efficiency import build_efficiency_summary


def test_efficiency_summary_has_required_fields():
    summary = build_efficiency_summary(runtime_seconds=1.2, peak_memory_mb=256.0, candidate_count=400, pruned_candidate_count=280)
    assert summary["pruning_ratio"] == 0.7


def test_efficiency_summary_handles_zero_candidates():
    summary = build_efficiency_summary(runtime_seconds=0.0, peak_memory_mb=0.0, candidate_count=0, pruned_candidate_count=0)
    assert "pruning_ratio" in summary
    assert summary["pruning_ratio"] == 0.0


def test_efficiency_summary_contains_all_keys():
    summary = build_efficiency_summary(runtime_seconds=5.0, peak_memory_mb=512.0, candidate_count=100, pruned_candidate_count=30)
    expected = {"runtime_seconds", "peak_memory_mb", "candidate_count", "pruned_candidate_count", "pruning_ratio"}
    assert expected.issubset(summary.keys())
