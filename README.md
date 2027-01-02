<div align="center">

<img src="assets/hero-banner.svg" alt="mlops-feature-registry-ab-experimentation — Studio Cream & Burgundy Claret" width="1000">

<br/>

[![CI](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/mlops-feature-registry-ab-experimentation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-FBF7F5?style=flat-square&labelColor=881337)
![Dependencies](https://img.shields.io/badge/dependencies-0%20runtime-1E293B?style=flat-square)
![Tests](https://img.shields.io/badge/tests-24%20passing-10B981?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p><strong>MLOps Feature Store, Registry & A/B Lab</strong> — Point-in-time leak-free feature joins, SHA-256 dataset fingerprinted model registry, PSI drift & shadow evaluation, and sequential A/B statistics.</p>

</div>

---

## 1. Architecture & Workflow Visuals

### Visual 1: Mlops Ab Lifecycle

<div align="center">
  <img src="assets/mlops-ab-lifecycle.gif" alt="mlops-feature-registry-ab-experimentation — Mlops Ab Lifecycle" width="940">
</div>

**What this visual shows and why it matters:** Traces features through point-in-time joins, model registration with SHA-256 lineage, PSI drift and shadow scoring, and SRM-verified sequential A/B promotion.

---

## 2. Why This Matters

Production ML fails silently from temporal feature leakage, untracked model promotions, feature drift, and peeking-inflated A/B tests. This zero-dependency MLOps kit unifies point-in-time feature joins, gated model lifecycle transitions, PSI/shadow promotion checks, and Sample Ratio Mismatch plus O'Brien-Fleming sequential testing.

---

## 3. Module & Capability Matrix

| Module | Core Primitives | Guarantees & Failure Modes Handled |
| --- | --- | --- |
| `feature_store.py` | PointInTimeFeatureStore | Eliminates time-travel leakage by enforcing event-time and ingestion-time cutoffs |
| `registry.py` | ModelRegistry, dataset_fingerprint | Enforces valid stage transitions, dataset SHA-256 provenance, and one-click rollback |
| `drift.py` | population_stability_index, shadow_evaluate, promotion_decision | Quantifies distribution shift and champion-vs-challenger shadow deltas |
| `stats.py / cli.py` | sample_ratio_mismatch, two_proportion_z_test, obrien_fleming_alpha, mlops-ab-demo | Statistical guardrails for online experiments and full lifecycle CLI |

---

## 4. Quickstart & Runnable Walkthrough

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
mlops-ab-demo
```

---

## 5. Verification & Quality Summary

| Check | Status | Details |
| --- | --- | --- |
| Automated Test Suite | Passing (`24` tests) | Covers core paths, boundary conditions, failure/recovery, adversarial inputs, and CLI smoke tests |
| Visual Identity | Bespoke Luxury Theme | `Studio Cream & Burgundy Claret` animated SVG hero (`assets/hero-banner.svg`) + animated workflow visual(s) |
| Runtime Footprint | `0 runtime` | Deterministic, local-first execution with reproducible seeds |
| Security & IP Hygiene | Verified (`0` leaks) | Zero secrets, zero private URLs, zero external credentials — see [`SECURITY.md`](SECURITY.md) |

---

## 6. Security & Scope Boundary

This repository is strictly a **standalone, synthetic open-source reference kit** designed for reproducible engineering verification, architecture evaluation, and CI testing. It contains **no production credentials, no private endpoints, and no proprietary application internals**. See [`SECURITY.md`](SECURITY.md) for responsible disclosure guidelines and [`LICENSE`](LICENSE) for MIT licensing terms.
---

## Multi-Language Proof Suite

This repository is part of a **37-repository polyglot open-source engineering suite** spanning 7 production languages and infrastructure stacks. Explore the full [AI Engineering Proof Hub](https://github.com/lois4801/ai-engineering-proof-hub) or jump directly to native flagship repositories:

| Language / Stack | Flagship Repository | Focus Area |
| :--- | :--- | :--- |
| **Python** | [ai-systems-engineering-capstone-kit](https://github.com/lois4801/ai-systems-engineering-capstone-kit) | Unified 6-role AI, ML, Gen AI, Agentic, SWE & FDE primitives |
| **TypeScript** | [ts-agentic-streaming-sdk-kit](https://github.com/lois4801/ts-agentic-streaming-sdk-kit) | SSE/NDJSON streaming, incremental PII redaction & HITL tool sandbox |
| **Go** | [go-ai-gateway-rate-limiter](https://github.com/lois4801/go-ai-gateway-rate-limiter) | Race-free sharded rate limiter, failover router & idempotency middleware |
| **Java 21** | [java-enterprise-ai-workflow-engine](https://github.com/lois4801/java-enterprise-ai-workflow-engine) | Immutable DAG Saga orchestrator, tenant RBAC & SHA-256 audit ledger |
| **C# / .NET 8** | [dotnet-ai-adapter-kit](https://github.com/lois4801/dotnet-ai-adapter-kit) | Enterprise .NET AI provider adapter, circuit breaker & escalation hooks |
| **SQL / dbt** | [sql-dbt-data-quality-kit](https://github.com/lois4801/sql-dbt-data-quality-kit) | ELT runner, data quality gates & dbt staging/mart schema tests |
| **Terraform HCL** | [multicloud-ai-terraform-iac](https://github.com/lois4801/multicloud-ai-terraform-iac) | Multi-cloud AI infrastructure, budget guardrails & policy-as-code |
