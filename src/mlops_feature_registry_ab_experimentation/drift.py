"""Champion-vs-Challenger monitoring: Population Stability Index (PSI) drift trigger and
shadow evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

PSI_EPSILON = 1e-6


def _quantile_edges(reference: Sequence[float], bins: int) -> list[float]:
    ordered = sorted(float(v) for v in reference)
    edges = [ordered[0]]
    for i in range(1, bins):
        pos = i * (len(ordered) - 1) / bins
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(ordered) - 1)
        edges.append(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))
    edges.append(ordered[-1])
    # Collapse duplicate edges from low-cardinality features.
    unique = [edges[0]]
    for e in edges[1:]:
        if e > unique[-1]:
            unique.append(e)
    return unique


def _bin_shares(values: Sequence[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) - 1)
    for v in values:
        v = float(v)
        idx = len(counts) - 1
        for i in range(len(counts)):
            upper = edges[i + 1]
            if v < upper or (i == len(counts) - 1 and v <= upper) or v < edges[0] and i == 0:
                idx = i
                break
        if v < edges[0]:
            idx = 0
        counts[idx] += 1
    total = max(1, len(values))
    return [c / total for c in counts]


def population_stability_index(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    """PSI = sum((current% - reference%) * ln(current% / reference%)).

    Rule of thumb: < 0.10 no significant shift, 0.10-0.25 moderate shift, > 0.25 significant shift."""
    if len(reference) < 2 or len(current) < 1:
        raise ValueError("reference needs at least 2 values and current at least 1")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    edges = _quantile_edges(reference, bins)
    if len(edges) < 2:
        edges = [edges[0] - 0.5, edges[0] + 0.5]
    ref = _bin_shares(reference, edges)
    cur = _bin_shares(current, edges)
    psi = 0.0
    for r, c in zip(ref, cur):
        r = max(r, PSI_EPSILON)
        c = max(c, PSI_EPSILON)
        psi += (c - r) * math.log(c / r)
    return psi


def psi_severity(psi: float) -> str:
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate_shift"
    return "significant_shift"


@dataclass
class ShadowEvaluation:
    samples: int
    champion_accuracy: float
    challenger_accuracy: float
    agreement_rate: float
    challenger_wins: int
    champion_wins: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def shadow_evaluate(labels: Sequence[int], champion_preds: Sequence[int], challenger_preds: Sequence[int]) -> ShadowEvaluation:
    """Score the challenger on live traffic without serving its predictions to users."""
    n = len(labels)
    if not (n == len(champion_preds) == len(challenger_preds)) or n == 0:
        raise ValueError("labels and predictions must be non-empty and equal length")
    champ_correct = [int(p == y) for p, y in zip(champion_preds, labels)]
    chall_correct = [int(p == y) for p, y in zip(challenger_preds, labels)]
    return ShadowEvaluation(
        samples=n,
        champion_accuracy=round(sum(champ_correct) / n, 6),
        challenger_accuracy=round(sum(chall_correct) / n, 6),
        agreement_rate=round(sum(int(a == b) for a, b in zip(champion_preds, challenger_preds)) / n, 6),
        challenger_wins=sum(1 for a, b in zip(champ_correct, chall_correct) if b > a),
        champion_wins=sum(1 for a, b in zip(champ_correct, chall_correct) if a > b),
    )


def promotion_decision(psi_by_feature: dict[str, float], shadow: ShadowEvaluation, *, psi_threshold: float = 0.25,
                       min_accuracy_gain: float = 0.0) -> dict[str, Any]:
    drifted = {f: round(v, 6) for f, v in psi_by_feature.items() if v >= psi_threshold}
    gain = shadow.challenger_accuracy - shadow.champion_accuracy
    if drifted:
        decision = "hold_and_investigate_drift"
    elif gain > min_accuracy_gain:
        decision = "promote_challenger_to_canary"
    else:
        decision = "keep_champion"
    return {
        "decision": decision,
        "drifted_features": drifted,
        "accuracy_gain": round(gain, 6),
        "psi_threshold": psi_threshold,
    }
