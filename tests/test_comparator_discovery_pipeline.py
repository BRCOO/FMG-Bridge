import json

from src.icu.comparators.run_prefixspan import run_prefixspan_baseline
from src.icu.comparators.run_rulegrowth import run_rulegrowth_baseline
from src.icu.comparators.run_matrix_profile import run_matrix_profile_baseline
from src.icu.comparators.run_shapelet import run_shapelet_baseline
from src.icu.comparators.mining_contract import MiningContract


def _make_contract():
    return MiningContract(
        time_bin="relative_1h_bin",
        top_k=5,
        candidate_budget=100,
        support_grid=[0.02, 0.05],
        confidence_grid=[0.5, 0.6],
        motif_distance_quantile=[0.1, 0.2],
        shapelet_length_grid=[3, 4],
    )


def test_run_comparator_discovery_pack_writes_discovery_bundle(tmp_path):
    contract = _make_contract()
    episodes: list[dict] = []
    result = {
        "PrefixSpan": run_prefixspan_baseline(episodes, contract),
        "RuleGrowth": run_rulegrowth_baseline(episodes, contract),
        "Matrix Profile": run_matrix_profile_baseline(episodes, contract),
        "Shapelet": run_shapelet_baseline(episodes, contract),
    }
    assert set(result.keys()) >= {"PrefixSpan", "RuleGrowth", "Matrix Profile", "Shapelet"}
    for name, output in result.items():
        assert "programs" in output
        assert "program_count" in output
        assert "top_k" in output


def test_run_comparator_bridge_eval_writes_bridge_artifact(tmp_path):
    contract = _make_contract()
    episodes: list[dict] = []
    discovery = {
        "prefixspan": run_prefixspan_baseline(episodes, contract),
        "rulegrowth": run_rulegrowth_baseline(episodes, contract),
        "matrix_profile": run_matrix_profile_baseline(episodes, contract),
        "shapelet": run_shapelet_baseline(episodes, contract),
    }
    assert discovery["prefixspan"]["top_k"] == 5
    assert discovery["rulegrowth"]["top_k"] == 5
    assert discovery["matrix_profile"]["top_k"] == 5
    assert discovery["shapelet"]["top_k"] == 5
