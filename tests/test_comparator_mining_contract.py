from src.icu.comparators.mining_contract import load_mining_contract


def test_load_mining_contract_reads_threshold_grid():
    contract = load_mining_contract("docs/experiments/icde_mining_contract.json")
    assert contract.support_grid == [0.02, 0.05, 0.08]


def test_load_mining_contract_has_required_fields():
    contract = load_mining_contract("docs/experiments/icde_mining_contract.json")
    assert contract.top_k == 10
    assert contract.candidate_budget == 2000
    assert len(contract.confidence_grid) > 0
    assert len(contract.motif_distance_quantile) > 0
    assert len(contract.shapelet_length_grid) > 0
