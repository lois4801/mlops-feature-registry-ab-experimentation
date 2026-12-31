<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img src="assets/hero-light.svg" alt="mlops-feature-registry-ab-experimentation — feature store, model registry, drift, and A/B experimentation" width="1000">
</picture>

<br/>

[![CI](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-047857?style=flat-square)
![Dependencies](https://img.shields.io/badge/dependencies-0%20runtime-0F766E?style=flat-square)
![Focus](https://img.shields.io/badge/focus-MLOps%20%2B%20experimentation-4338CA?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p>An end-to-end <strong>Machine Learning Operations (MLOps)</strong> lifecycle and online experimentation engine: a point-in-time <strong>Feature Store</strong>, an <strong>MLflow-style Model Registry</strong> with dataset lineage and instant rollback, <strong>Champion-vs-Challenger</strong> Population Stability Index (PSI) drift checks with shadow evaluation, and <strong>online A/B experimentation</strong> statistics.</p>

</div>

<img src="assets/divider.svg" alt="" width="100%">

> [!TIP]
> **Recruiter quick check:** inspect the 4 scoped merged [Pull Requests](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/pulls?q=is%3Apr+is%3Amerged), confirm Continuous Integration (CI) passes on Python 3.10–3.12, and run `python -m mlops_feature_registry_ab_experimentation --markdown-out report.md`.

## What Is This Repository For? (Plain-English Overview)

Shipping a Machine Learning (ML) model is a lifecycle, not a one-time event. Teams must train on data that would actually have been available at prediction time, track exactly which data produced each model version, notice when live data drifts, and prove with statistics that a new experience really helps users.

| Stage | What it proves |
| --- | --- |
| Point-in-time Feature Store | Temporal joins only use feature values whose event time **and** ingestion time are at or before the observation time, preventing future leakage and late-backfill leakage |
| Model Registry | Monotonic versions, dataset Secure Hash Algorithm 256-bit (SHA-256) lineage, Model Cards, stage transitions `staging → canary → production → archived`, and instant rollback |
| Champion vs. Challenger | PSI drift trigger (stable < 0.10, moderate 0.10–0.25, significant > 0.25) plus shadow evaluation that scores the challenger without serving it |
| Online A/B experimentation | Sample Ratio Mismatch (SRM) chi-square test, two-proportion z-test with 95% Confidence Interval (CI), sequential testing with O'Brien-Fleming alpha spending, and Controlled-experiment Using Pre-Experiment Data (CUPED) variance reduction |

## Animated Workflow

<div align="center">
  <img src="assets/mlops-ab-lifecycle.gif" alt="MLOps lifecycle from feature store to model registry, drift monitoring, and A/B experimentation" width="850">
</div>

**Plain-English Explanation:** Historical feature values are stored with both event and ingestion timestamps, and training rows are joined point-in-time so no future information leaks in (Step 01). Each trained model is registered with a fingerprint of its training data, a Model Card, and a stage (Step 02). A challenger model is scored in shadow mode while PSI checks whether live feature distributions drifted (Step 03). If the challenger is promoted, it moves through canary to production, and one command rolls production back to the previous version (Step 04). Online A/B tests then check randomization health (SRM), measure lift with a confidence interval, control false positives across interim looks, and use CUPED to detect smaller effects with the same traffic (Step 05).

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v --tb=short
python -m mlops_feature_registry_ab_experimentation
python -m mlops_feature_registry_ab_experimentation --json-out report.json --markdown-out report.md --model-card-out model_card.md
```

## Design Decisions, Tradeoffs & Known Limitations

- **SQLite feature store:** uses Python's built-in `sqlite3` so point-in-time joins are real Structured Query Language (SQL) queries without external services.
- **Standard-library statistics:** normal distribution probabilities come from `statistics.NormalDist`, and the chi-square survival function for one degree of freedom uses `math.erfc`.
- **Sequential boundaries:** the alpha-spending function is the common Lan-DeMets approximation to O'Brien-Fleming boundaries.
- **Single production invariant:** promoting a version archives the previous production version, so rollback has exactly one target lineage.

## Scoped Pull Request History

| PR | Branch | Scope |
|---|---|---|
| [#1](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/pull/1) | `feat/core-schemas` | Point-in-time Feature Store and Model Registry contracts with lineage + unit tests |
| [#2](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/pull/2) | `feat/core-engine` | PSI drift, shadow evaluation, promotion decisions, and A/B statistics (SRM, z-test, sequential, CUPED) + tests |
| [#3](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/pull/3) | `feat/cli-and-reporting` | Command-line lifecycle demo, JSON / Markdown reports, Model Card export + integration tests |
| [#4](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/pull/4) | `docs/animated-readme-and-architecture` | Dark/Light animated SVG hero banners, studio-grade workflow GIF, and executive README |
