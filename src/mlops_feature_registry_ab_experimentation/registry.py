"""MLflow-style Model Registry: versioning, dataset Secure Hash Algorithm 256-bit (SHA-256)
lineage, Model Card generation, stage transitions, and instant rollback."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

STAGES = ("none", "staging", "canary", "production", "archived")
ALLOWED_TRANSITIONS = {
    "none": {"staging"},
    "staging": {"canary", "archived"},
    "canary": {"production", "staging", "archived"},
    "production": {"archived"},
    "archived": {"staging"},
}


def dataset_fingerprint(records: list[dict[str, Any]]) -> str:
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class ModelVersion:
    name: str
    version: int
    dataset_sha256: str
    metrics: dict[str, float]
    params: dict[str, Any] = field(default_factory=dict)
    stage: str = "none"
    intended_use: str = "Synthetic demonstration model"
    limitations: str = "Trained on synthetic data only; not validated on real customer data."

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "stage": self.stage,
            "dataset_sha256": self.dataset_sha256,
            "metrics": dict(self.metrics),
            "params": dict(self.params),
        }


class StageTransitionError(ValueError):
    pass


class ModelRegistry:
    def __init__(self) -> None:
        self._versions: dict[str, list[ModelVersion]] = {}
        self._production_history: dict[str, list[int]] = {}
        self.events: list[dict[str, Any]] = []

    def register(self, name: str, dataset_sha256: str, metrics: dict[str, float], params: dict[str, Any] | None = None) -> ModelVersion:
        if len(dataset_sha256) != 64 or any(c not in "0123456789abcdef" for c in dataset_sha256.lower()):
            raise ValueError("dataset_sha256 must be a 64-character hexadecimal SHA-256 digest")
        versions = self._versions.setdefault(name, [])
        mv = ModelVersion(name=name, version=len(versions) + 1, dataset_sha256=dataset_sha256.lower(),
                          metrics=dict(metrics), params=dict(params or {}))
        versions.append(mv)
        self.events.append({"event": "register", "name": name, "version": mv.version})
        return mv

    def get(self, name: str, version: int) -> ModelVersion:
        versions = self._versions.get(name, [])
        if version < 1 or version > len(versions):
            raise KeyError(f"{name} version {version} not found")
        return versions[version - 1]

    def list_versions(self, name: str) -> list[ModelVersion]:
        return list(self._versions.get(name, []))

    def by_stage(self, name: str, stage: str) -> list[ModelVersion]:
        return [mv for mv in self._versions.get(name, []) if mv.stage == stage]

    def production(self, name: str) -> ModelVersion | None:
        current = self.by_stage(name, "production")
        return current[-1] if current else None

    def transition(self, name: str, version: int, target: str) -> ModelVersion:
        if target not in STAGES:
            raise StageTransitionError(f"unknown stage '{target}'")
        mv = self.get(name, version)
        if target not in ALLOWED_TRANSITIONS[mv.stage]:
            raise StageTransitionError(f"illegal transition {mv.stage} -> {target} for {name} v{version}")
        previous = mv.stage
        if target == "production":
            for other in self.by_stage(name, "production"):
                other.stage = "archived"
                self.events.append({"event": "archive_previous_production", "name": name, "version": other.version})
            self._production_history.setdefault(name, []).append(version)
        mv.stage = target
        self.events.append({"event": "transition", "name": name, "version": version, "from": previous, "to": target})
        return mv

    def rollback(self, name: str) -> ModelVersion:
        """Instantly restore the most recent previously promoted production version."""
        stack = self._production_history.setdefault(name, [])
        current = self.production(name)
        # The stack records the production lineage; the top entry is the current production version.
        while stack and current is not None and stack[-1] != current.version:
            stack.pop()
        if len(stack) < 2:
            raise StageTransitionError(f"no previous production version to roll back to for {name}")
        stack.pop()
        target_version = stack[-1]
        if current is not None:
            current.stage = "archived"
        restored = self.get(name, target_version)
        restored.stage = "production"
        self.events.append({"event": "rollback", "name": name,
                            "from_version": None if current is None else current.version, "to_version": target_version})
        return restored

    def model_card(self, name: str, version: int) -> str:
        mv = self.get(name, version)
        lines = [
            f"# Model Card: {mv.name} v{mv.version}",
            "",
            f"- **Stage:** {mv.stage}",
            f"- **Training dataset SHA-256 lineage:** {mv.dataset_sha256}",
            f"- **Intended use:** {mv.intended_use}",
            f"- **Limitations:** {mv.limitations}",
            "",
            "## Metrics",
            "",
            "| Metric | Value |",
            "| --- | --- |",
        ]
        lines += [f"| {k} | {v} |" for k, v in sorted(mv.metrics.items())]
        lines += ["", "## Parameters", "", "| Parameter | Value |", "| --- | --- |"]
        lines += [f"| {k} | {v} |" for k, v in sorted(mv.params.items())] or ["| (none) | - |"]
        lines.append("")
        return "\n".join(lines)
