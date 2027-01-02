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
## Multi-Language Implementations

Alongside the primary Python package in `src/`, this repository includes native, zero-dependency ports of its core domain engine under `implementations/`:

| Language | Folder | Local Verification Command |
| :--- | :--- | :--- |
| **TypeScript** | `implementations/typescript/` | `node --test implementations/typescript/index.test.ts` |
| **Go** | `implementations/go/` | `cd implementations/go && go test ./...` |
| **Java 21** | `implementations/java/` | `javac implementations/java/*.java && java -cp implementations/java CoreEngineTest` |
| **C11** | `implementations/c/` | `gcc -std=c11 -Wall -Wextra -Werror implementations/c/test_core.c -o /tmp/test_core && /tmp/test_core` |
| **C# / .NET 8** | `implementations/csharp/` | `dotnet test implementations/csharp/CoreEngine.csproj` |
| **SQLite SQL** | `implementations/sql/` | `sqlite3 :memory: < implementations/sql/schema.sql` |
