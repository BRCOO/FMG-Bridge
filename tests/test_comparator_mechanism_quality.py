import numpy as np
from src.icu.comparators.mechanism_quality import (
    compute_anchor_lift,
    compute_lead_time_concentration,
    compute_rank_stability,
    compute_redundancy_penalty,
    compute_track_a_summary,
)


def _make_dummy_firings(n_episodes=20, n_programs=10):
    firings = {}
    for i in range(n_episodes):
        eid = f"ep_{i}"
        firings[eid] = {}
        for j in range(n_programs):
            firings[eid][f"prog_{j}"] = {
                "score": float(1.0 - j / n_programs),
                "method": "prefixspan",
            }
    return firings


def test_compute_anchor_lift_returns_dict():
    firings = {"test": _make_dummy_firings(20)}
    labels = {"test": [1 if i < 10 else 0 for i in range(20)]}
    # Ensure label order matches eid order
    eids = list(firings["test"].keys())
    labels["test"] = [1 if i < 10 else 0 for i in range(20)]
    result = compute_anchor_lift(firings, labels)
    assert "lift" in result


def test_compute_lead_time_concentration_returns_dict(tmp_path):
    firings = {"test": _make_dummy_firings(20)}
    records = []
    for i in range(20):
        r = type("Record", (), {"episode_id": f"ep_{i}", "shape": (24, 10)})()
        records.append(r)
    result = compute_lead_time_concentration(firings, records)
    assert "concentration" in result


def test_compute_rank_stability_returns_dict():
    firings = {"test": _make_dummy_firings(30, 15)}
    result = compute_rank_stability(firings)
    assert "spearman_mean" in result


def test_compute_redundancy_penalty_returns_dict():
    paper_rows = {
        "PrefixSpan": {
            "programs": {
                f"p{j}": {"events": [f"HR:level_{j % 3}", "RR:up"]}
                for j in range(10)
            },
        },
    }
    result = compute_redundancy_penalty(paper_rows)
    assert "PrefixSpan" in result


def test_track_a_summary_contains_all_four_blocks(tmp_path):
    firings = {"train": _make_dummy_firings(10), "test": _make_dummy_firings(20)}
    labels = {"train": [1, 0] * 5, "test": [1, 0] * 10}
    paper_rows = {"PrefixSpan": {"programs": {"p1": {"events": ["HR:up"]}}}}
    records = []
    for i in range(20):
        r = type("Record", (), {"episode_id": f"ep_{i}", "shape": (24, 10)})()
        records.append(r)
    result = compute_track_a_summary(firings, labels, paper_rows, records)
    assert "anchor_lift" in result
    assert "lead_time_concentration" in result
    assert "cross_cohort_rank_stability" in result
    assert "redundancy_penalty" in result
