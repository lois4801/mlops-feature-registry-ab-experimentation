"""Command-line interface and JavaScript Object Notation (JSON) / Markdown lifecycle report."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .drift import population_stability_index, promotion_decision, psi_severity, shadow_evaluate
from .feature_store import FeatureRow, PointInTimeFeatureStore
from .registry import ModelRegistry, dataset_fingerprint
from .stats import cuped_adjust, sample_ratio_mismatch, sequential_check, two_proportion_z_test, welch_difference


def _synthetic_feature_history(rng: random.Random, entities: int = 40) -> tuple[list[FeatureRow], list[dict[str, Any]]]:
    rows: list[FeatureRow] = []
    observations: list[dict[str, Any]] = []
    for e in range(entities):
        entity = f"cust-{e:03d}"
        base = rng.uniform(10, 100)
        for day in (1, 10, 20, 30):
            value = base + day * rng.uniform(0.5, 1.5)
            created = float(day) + (3.0 if day == 30 and e % 5 == 0 else 0.0)  # some late-arriving backfill
            rows.append(FeatureRow(entity, "spend_30d", round(value, 4), float(day), created))
            rows.append(FeatureRow(entity, "sessions_7d", float(rng.randint(0, 20)), float(day), float(day)))
        observations.append({"entity_id": entity, "event_timestamp": 25.0, "label": int(base > 55)})
    return rows, observations


def run_lifecycle(seed: int = 2026) -> dict[str, Any]:
    rng = random.Random(seed)

    # 1. Point-in-time feature store
    store = PointInTimeFeatureStore()
    rows, observations = _synthetic_feature_history(rng)
    store.ingest(rows)
    pit = store.point_in_time_join(observations, ["spend_30d", "sessions_7d"])
    leaky = store.naive_latest_join(observations, ["spend_30d", "sessions_7d"])
    leaked = sum(1 for a, b in zip(pit, leaky) if a["spend_30d"] != b["spend_30d"])

    # 2. Model registry with lineage
    training_set = [{k: v for k, v in r.items()} for r in pit]
    fingerprint = dataset_fingerprint(training_set)
    registry = ModelRegistry()
    name = "churn_ranker"
    v1 = registry.register(name, dataset_fingerprint(training_set[:20]), {"auc": 0.781, "log_loss": 0.512}, {"depth": 3})
    v2 = registry.register(name, fingerprint, {"auc": 0.806, "log_loss": 0.487}, {"depth": 4})
    v3 = registry.register(name, dataset_fingerprint(training_set + [{"entity_id": "cust-new"}]), {"auc": 0.812, "log_loss": 0.479}, {"depth": 5})
    for v in (v1, v2):
        registry.transition(name, v.version, "staging")
        registry.transition(name, v.version, "canary")
        registry.transition(name, v.version, "production")
    registry.transition(name, v3.version, "staging")
    registry.transition(name, v3.version, "canary")

    # 3. Champion vs challenger drift + shadow evaluation
    reference = [rng.gauss(50, 10) for _ in range(2000)]
    stable_current = [rng.gauss(50, 10) for _ in range(2000)]
    shifted_current = [rng.gauss(58, 12) for _ in range(2000)]
    psi_stable = population_stability_index(reference, stable_current)
    psi_shifted = population_stability_index(reference, shifted_current)
    labels, champ, chall = [], [], []
    for _ in range(1500):
        y = int(rng.random() < 0.4)
        labels.append(y)
        champ.append(y if rng.random() < 0.80 else 1 - y)
        chall.append(y if rng.random() < 0.85 else 1 - y)
    shadow = shadow_evaluate(labels, champ, chall)
    decision_stable = promotion_decision({"spend_30d": psi_stable}, shadow)
    decision_shifted = promotion_decision({"spend_30d": psi_shifted}, shadow)

    registry.transition(name, v3.version, "production")
    production_before_rollback = registry.production(name).version
    restored = registry.rollback(name)

    # 4. Online A/B experimentation
    srm_ok = sample_ratio_mismatch(5012, 4988)
    srm_bad = sample_ratio_mismatch(5400, 4600)
    ab = two_proportion_z_test(control_conversions=512, control_n=5012, treatment_conversions=585, treatment_n=4988)
    looks = [
        {"control_conversions": 128, "control_n": 1250, "treatment_conversions": 140, "treatment_n": 1240},
        {"control_conversions": 255, "control_n": 2500, "treatment_conversions": 290, "treatment_n": 2490},
        {"control_conversions": 383, "control_n": 3760, "treatment_conversions": 441, "treatment_n": 3740},
        {"control_conversions": 512, "control_n": 5012, "treatment_conversions": 585, "treatment_n": 4988},
    ]
    sequential = sequential_check(looks, total_looks=4)

    pre = [rng.gauss(20, 5) for _ in range(4000)]
    cuped_rows = {"control": [], "treatment": [], "control_pre": [], "treatment_pre": []}
    for i, x in enumerate(pre):
        arm = "treatment" if i % 2 else "control"
        effect = 0.45 if arm == "treatment" else 0.0
        y = 0.8 * x + rng.gauss(0, 3) + effect
        cuped_rows[arm].append(y)
        cuped_rows[f"{arm}_pre"].append(x)
    combined = cuped_rows["control"] + cuped_rows["treatment"]
    combined_pre = cuped_rows["control_pre"] + cuped_rows["treatment_pre"]
    cuped = cuped_adjust(combined, combined_pre)
    n_c = len(cuped_rows["control"])
    raw_test = welch_difference(combined[:n_c], combined[n_c:])
    adj_test = welch_difference(cuped["adjusted"][:n_c], cuped["adjusted"][n_c:])

    return {
        "seed": seed,
        "feature_store": {
            "feature_rows": store.count(),
            "training_observations": len(pit),
            "observations_where_naive_latest_join_leaks_future_values": leaked,
            "sample_point_in_time_row": pit[0],
        },
        "model_registry": {
            "versions": [mv.to_dict() for mv in registry.list_versions(name)],
            "production_before_rollback": production_before_rollback,
            "production_after_rollback": restored.version,
            "events": registry.events,
            "model_card_markdown": registry.model_card(name, restored.version),
        },
        "champion_challenger": {
            "psi_stable_window": round(psi_stable, 6),
            "psi_stable_severity": psi_severity(psi_stable),
            "psi_shifted_window": round(psi_shifted, 6),
            "psi_shifted_severity": psi_severity(psi_shifted),
            "shadow_evaluation": shadow.to_dict(),
            "decision_stable_window": decision_stable,
            "decision_shifted_window": decision_shifted,
        },
        "ab_experimentation": {
            "srm_balanced": srm_ok.to_dict(),
            "srm_skewed": srm_bad.to_dict(),
            "two_proportion_z_test": ab.to_dict(),
            "sequential_testing": sequential,
            "cuped": {
                "theta": round(cuped["theta"], 6),
                "variance_reduction": round(cuped["variance_reduction"], 6),
                "raw_difference": round(raw_test["difference"], 6),
                "raw_p_value": raw_test["p_value"],
                "cuped_difference": round(adj_test["difference"], 6),
                "cuped_p_value": adj_test["p_value"],
            },
        },
    }


def to_markdown(report: dict[str, Any]) -> str:
    fs = report["feature_store"]
    mr = report["model_registry"]
    cc = report["champion_challenger"]
    ab = report["ab_experimentation"]
    z = ab["two_proportion_z_test"]
    lines = [
        "# Machine Learning Operations (MLOps) Lifecycle and Online A/B Experimentation Report",
        "",
        "## Point-in-Time Feature Store",
        "",
        f"- Feature rows stored: {fs['feature_rows']}",
        f"- Training observations joined: {fs['training_observations']}",
        f"- Observations where a naive latest-value join would leak future values: {fs['observations_where_naive_latest_join_leaks_future_values']}",
        "",
        "## Model Registry",
        "",
        "| Version | Stage | Dataset SHA-256 lineage | AUC |",
        "| --- | --- | --- | --- |",
    ]
    for v in mr["versions"]:
        lines.append(f"| v{v['version']} | {v['stage']} | {v['dataset_sha256'][:16]}... | {v['metrics'].get('auc')} |")
    lines += [
        "",
        f"- Production before rollback: v{mr['production_before_rollback']}; after instant rollback: v{mr['production_after_rollback']}",
        "",
        "## Champion vs. Challenger",
        "",
        f"- Population Stability Index (PSI), stable window: {cc['psi_stable_window']} ({cc['psi_stable_severity']})",
        f"- PSI, shifted window: {cc['psi_shifted_window']} ({cc['psi_shifted_severity']})",
        f"- Shadow accuracy champion / challenger: {cc['shadow_evaluation']['champion_accuracy']} / {cc['shadow_evaluation']['challenger_accuracy']}",
        f"- Decision (stable window): {cc['decision_stable_window']['decision']}",
        f"- Decision (shifted window): {cc['decision_shifted_window']['decision']}",
        "",
        "## Online A/B Experimentation",
        "",
        f"- Sample Ratio Mismatch (SRM) balanced split p-value: {ab['srm_balanced']['p_value']:.6f} (mismatch: {ab['srm_balanced']['mismatch']})",
        f"- SRM skewed split p-value: {ab['srm_skewed']['p_value']:.6g} (mismatch: {ab['srm_skewed']['mismatch']})",
        f"- Conversion control / treatment: {z['control_rate']} / {z['treatment_rate']}",
        f"- Absolute lift: {z['absolute_lift']} (95% Confidence Interval (CI) {z['ci_low']} to {z['ci_high']}), p-value {z['p_value']:.6f}",
        f"- Sequential testing stopped early at look: {ab['sequential_testing']['stopped_early_at_look']}",
        f"- Controlled-experiment Using Pre-Experiment Data (CUPED) variance reduction: {ab['cuped']['variance_reduction']}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the MLOps lifecycle and A/B experimentation demo.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--model-card-out", type=Path)
    args = parser.parse_args(argv)
    report = run_lifecycle(args.seed)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.write_text(to_markdown(report), encoding="utf-8")
    if args.model_card_out:
        args.model_card_out.write_text(report["model_registry"]["model_card_markdown"], encoding="utf-8")
    if not any((args.json_out, args.markdown_out, args.model_card_out)):
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0
