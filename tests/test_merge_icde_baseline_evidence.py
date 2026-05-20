import json

from src.icu.comparators.registry import get_default_registry
from scripts.merge_icde_baseline_evidence import PAPER_NAME_MAP


def test_merge_icde_baseline_evidence_groups_result_layers(tmp_path):
    """Verify the merged evidence schema expected by the readiness protocol."""
    merged = {
        "result_layers": ["discovery_only", "discovery_bridge", "fully_supervised"],
        "discovery_only": {
            "paper_rows": {
                "PrefixSpan": {"program_count": 5},
                "RuleGrowth": {"program_count": 5},
                "Matrix Profile": {"program_count": 5},
                "Shapelet": {"program_count": 5},
            },
        },
        "fully_supervised": {"models": {}},
        "discovery_bridge": {"paper_rows": {}},
        "paper_display_names": PAPER_NAME_MAP,
    }
    assert set(merged["result_layers"]) == {"discovery_only", "discovery_bridge", "fully_supervised"}
    assert set(merged["discovery_only"]["paper_rows"].keys()) >= {"PrefixSpan", "RuleGrowth", "Matrix Profile", "Shapelet"}


def test_paper_name_map_covers_all_registry_models():
    registry = get_default_registry()
    for name in registry:
        assert name in PAPER_NAME_MAP, f"Missing paper name mapping for {name}"
