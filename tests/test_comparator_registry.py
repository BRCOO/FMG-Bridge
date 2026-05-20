from src.icu.comparators.registry import get_default_registry


def test_default_registry_contains_submission_critical_families():
    registry = get_default_registry()
    assert "retain_seq" in registry
    assert "grud_lite" in registry
    assert "mtan_seq" in registry
    assert "adacare_seq" in registry
    assert "strats_seq" in registry


def test_registry_entry_has_required_fields():
    registry = get_default_registry()
    for name, spec in registry.items():
        assert spec.name == name
        assert spec.family
        assert spec.kind in ("supervised", "mining")
        assert spec.trainer


def test_registry_contains_all_mandatory_supervised():
    registry = get_default_registry()
    mandatory = {"lr_stats", "gbdt_stats", "retain_seq", "grud_lite", "mtan_seq", "adacare_seq", "strats_seq"}
    assert mandatory.issubset(registry.keys())
