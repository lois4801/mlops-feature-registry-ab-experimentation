
import pytest

from mlops_feature_registry_ab_experimentation.feature_store import FeatureRow, PointInTimeFeatureStore
from mlops_feature_registry_ab_experimentation.registry import ModelRegistry, StageTransitionError, dataset_fingerprint


def test_point_in_time_join_excludes_future_features():
    store = PointInTimeFeatureStore()
    store.ingest([
        FeatureRow("u1", "spend", 10.0, 1.0, 1.0),
        FeatureRow("u1", "spend", 20.0, 5.0, 5.0),
        FeatureRow("u1", "spend", 99.0, 9.0, 9.0),
    ])
    joined = store.point_in_time_join([{"entity_id": "u1", "event_timestamp": 6.0}], ["spend"])
    assert joined[0]["spend"] == 20.0
    assert store.naive_latest_join([{"entity_id": "u1", "event_timestamp": 6.0}], ["spend"])[0]["spend"] == 99.0


def test_point_in_time_join_excludes_late_arriving_backfill():
    store = PointInTimeFeatureStore()
    store.ingest([
        FeatureRow("u1", "spend", 10.0, 1.0, 1.0),
        FeatureRow("u1", "spend", 50.0, 4.0, 12.0),  # event happened at 4 but ingested at 12
    ])
    assert store.get_online_features("u1", ["spend"], as_of=6.0)["spend"] == 10.0
    assert store.get_online_features("u1", ["spend"], as_of=12.0)["spend"] == 50.0
    assert store.get_online_features("missing", ["spend"], as_of=12.0)["spend"] is None


def test_dataset_fingerprint_is_order_independent_for_keys_and_sensitive_to_data():
    a = dataset_fingerprint([{"x": 1, "y": 2}])
    b = dataset_fingerprint([{"y": 2, "x": 1}])
    c = dataset_fingerprint([{"x": 1, "y": 3}])
    assert a == b and a != c and len(a) == 64


def test_registry_versions_and_lineage():
    reg = ModelRegistry()
    fp = dataset_fingerprint([{"a": 1}])
    v1 = reg.register("m", fp, {"auc": 0.7})
    v2 = reg.register("m", fp, {"auc": 0.8})
    assert (v1.version, v2.version) == (1, 2)
    assert reg.get("m", 2).dataset_sha256 == fp
    with pytest.raises(ValueError):
        reg.register("m", "not-a-digest", {})
    with pytest.raises(KeyError):
        reg.get("m", 3)


def test_stage_transitions_and_single_production():
    reg = ModelRegistry()
    fp = "a" * 64
    reg.register("m", fp, {})
    reg.register("m", fp, {})
    with pytest.raises(StageTransitionError):
        reg.transition("m", 1, "production")  # none -> production is illegal
    for v in (1, 2):
        reg.transition("m", v, "staging")
        reg.transition("m", v, "canary")
        reg.transition("m", v, "production")
    assert reg.production("m").version == 2
    assert reg.get("m", 1).stage == "archived"
    assert len(reg.by_stage("m", "production")) == 1


def test_instant_rollback_restores_previous_production():
    reg = ModelRegistry()
    fp = "b" * 64
    for _ in range(3):
        reg.register("m", fp, {})
    for v in (1, 2, 3):
        reg.transition("m", v, "staging")
        reg.transition("m", v, "canary")
        reg.transition("m", v, "production")
    restored = reg.rollback("m")
    assert restored.version == 2 and reg.production("m").version == 2
    assert reg.get("m", 3).stage == "archived"
    assert reg.rollback("m").version == 1


def test_rollback_without_history_fails():
    reg = ModelRegistry()
    reg.register("m", "c" * 64, {})
    with pytest.raises(StageTransitionError):
        reg.rollback("m")


def test_model_card_contains_lineage_and_metrics():
    reg = ModelRegistry()
    fp = dataset_fingerprint([{"row": 1}])
    reg.register("m", fp, {"auc": 0.812}, {"depth": 5})
    card = reg.model_card("m", 1)
    assert fp in card and "| auc | 0.812 |" in card and "Model Card: m v1" in card
