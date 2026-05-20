import numpy as np

from src.icu.comparators.bridge import fit_frozen_bridge
from scripts.run_comparator_bridge_eval import _split_firings_by_method


def test_fit_frozen_bridge_uses_validation_selection_rule():
    manifest = {
        "top_k": 5,
        "bridge_encoding": "binary",
        "logistic_probe_grid": [0.01, 0.1, 1.0],
        "bridge_selection_metric": "auprc",
        "bridge_selection_rule": "best_validation_score",
    }
    train_programs = {
        "ep1": {"prog_a": {"score": 0.9}, "prog_b": {"score": 0.5}},
        "ep2": {"prog_a": {"score": 0.8}, "prog_c": {"score": 0.6}},
    }
    val_programs = {
        "ep3": {"prog_a": {"score": 0.7}, "prog_b": {"score": 0.4}},
    }
    test_programs = {
        "ep4": {"prog_a": {"score": 0.6}, "prog_b": {"score": 0.3}},
    }
    result = fit_frozen_bridge(
        train_programs=train_programs,
        val_programs=val_programs,
        test_programs=test_programs,
        labels={"train": [1, 0], "val": [1], "test": [1]},
        manifest=manifest,
    )
    assert result["selected_c"] in manifest["logistic_probe_grid"]


def test_split_firings_by_method_preserves_empty_episode_rows():
    firings = {
        "train": {
            "ep1": {"p1": {"score": 1.0, "method": "prefixspan"}},
            "ep2": {},
        },
        "val": {"ep3": {}},
        "test": {"ep4": {"p2": {"score": 0.5, "method": "prefixspan"}}},
    }
    per_method = _split_firings_by_method(firings)
    assert "prefixspan" in per_method
    assert set(per_method["prefixspan"]["train"].keys()) == {"ep1", "ep2"}
    assert per_method["prefixspan"]["train"]["ep2"] == {}


def test_fit_frozen_bridge_handles_empty_feature_matrix():
    manifest = {
        "top_k": 5,
        "bridge_encoding": "binary",
        "logistic_probe_grid": [0.01, 0.1, 1.0],
        "bridge_selection_metric": "auprc",
    }
    result = fit_frozen_bridge(
        train_programs={"ep1": {}, "ep2": {}},
        val_programs={"ep3": {}},
        test_programs={"ep4": {}},
        labels={"train": [1, 0], "val": [1], "test": [1]},
        manifest=manifest,
    )
    assert result["selected_c"] is None
    assert result["test_metrics"] == {}
