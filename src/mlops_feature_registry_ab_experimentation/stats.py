"""Online A/B experimentation statistics implemented with the Python standard library.

Includes the Sample Ratio Mismatch (SRM) chi-square test, the two-proportion z-test with a
95% confidence interval (CI), an O'Brien-Fleming alpha-spending sequential check, and
Controlled-experiment Using Pre-Experiment Data (CUPED) variance reduction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Sequence

_NORMAL = NormalDist()


def chi_square_sf_df1(x: float) -> float:
    """Survival function of the chi-square distribution with 1 degree of freedom."""
    if x <= 0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


@dataclass
class SrmResult:
    observed: tuple[int, int]
    expected_ratio: tuple[float, float]
    chi_square: float
    p_value: float
    mismatch: bool

    def to_dict(self) -> dict[str, Any]:
        return {"observed": list(self.observed), "expected_ratio": list(self.expected_ratio),
                "chi_square": round(self.chi_square, 6), "p_value": self.p_value, "mismatch": self.mismatch}


def sample_ratio_mismatch(control_n: int, treatment_n: int, expected_treatment_share: float = 0.5,
                          alpha: float = 0.001) -> SrmResult:
    """Detect broken randomization. SRM uses a strict alpha (default 0.001) by convention."""
    total = control_n + treatment_n
    if total <= 0 or not 0 < expected_treatment_share < 1:
        raise ValueError("counts must be positive and expected share within (0, 1)")
    expected_t = total * expected_treatment_share
    expected_c = total - expected_t
    chi = (control_n - expected_c) ** 2 / expected_c + (treatment_n - expected_t) ** 2 / expected_t
    p = chi_square_sf_df1(chi)
    return SrmResult((control_n, treatment_n), (1 - expected_treatment_share, expected_treatment_share), chi, p, p < alpha)


@dataclass
class TwoProportionResult:
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    relative_lift: float | None
    z_statistic: float
    p_value: float
    ci_low: float
    ci_high: float
    significant: bool

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        for k in ("control_rate", "treatment_rate", "absolute_lift", "z_statistic", "ci_low", "ci_high"):
            d[k] = round(d[k], 6)
        if d["relative_lift"] is not None:
            d["relative_lift"] = round(d["relative_lift"], 6)
        return d


def two_proportion_z_test(control_conversions: int, control_n: int, treatment_conversions: int, treatment_n: int,
                          alpha: float = 0.05) -> TwoProportionResult:
    if control_n <= 0 or treatment_n <= 0:
        raise ValueError("sample sizes must be positive")
    for conv, n in ((control_conversions, control_n), (treatment_conversions, treatment_n)):
        if not 0 <= conv <= n:
            raise ValueError("conversions must be between 0 and n")
    p_c = control_conversions / control_n
    p_t = treatment_conversions / treatment_n
    pooled = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / treatment_n))
    z = 0.0 if se_pooled == 0 else (p_t - p_c) / se_pooled
    p_value = 2 * (1 - _NORMAL.cdf(abs(z)))
    se_unpooled = math.sqrt(p_c * (1 - p_c) / control_n + p_t * (1 - p_t) / treatment_n)
    z_crit = _NORMAL.inv_cdf(1 - alpha / 2)
    diff = p_t - p_c
    return TwoProportionResult(
        control_rate=p_c,
        treatment_rate=p_t,
        absolute_lift=diff,
        relative_lift=None if p_c == 0 else diff / p_c,
        z_statistic=z,
        p_value=p_value,
        ci_low=diff - z_crit * se_unpooled,
        ci_high=diff + z_crit * se_unpooled,
        significant=p_value < alpha,
    )


def obrien_fleming_alpha(look: int, total_looks: int, alpha: float = 0.05) -> float:
    """Approximate O'Brien-Fleming cumulative alpha spent by a given look (Lan-DeMets style)."""
    if not 1 <= look <= total_looks:
        raise ValueError("look must be between 1 and total_looks")
    t = look / total_looks
    z_final = _NORMAL.inv_cdf(1 - alpha / 2)
    return min(alpha, 2 * (1 - _NORMAL.cdf(z_final / math.sqrt(t))))


def sequential_check(looks: list[dict[str, int]], total_looks: int, alpha: float = 0.05) -> dict[str, Any]:
    """Evaluate interim looks; stop early only when the p-value beats the spent-alpha boundary."""
    if len(looks) > total_looks:
        raise ValueError("more looks provided than planned")
    history = []
    stopped_at = None
    for i, look in enumerate(looks, start=1):
        res = two_proportion_z_test(look["control_conversions"], look["control_n"],
                                    look["treatment_conversions"], look["treatment_n"], alpha)
        boundary = obrien_fleming_alpha(i, total_looks, alpha)
        crossed = res.p_value < boundary
        history.append({"look": i, "information_fraction": round(i / total_looks, 4),
                        "p_value": res.p_value, "alpha_boundary": boundary, "crossed": crossed})
        if crossed and stopped_at is None:
            stopped_at = i
    return {"looks": history, "stopped_early_at_look": stopped_at, "total_looks": total_looks, "alpha": alpha}


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _variance(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def cuped_adjust(outcomes: Sequence[float], pre_experiment: Sequence[float]) -> dict[str, Any]:
    """CUPED: Y_adjusted = Y - theta * (X - mean(X)), theta = cov(Y, X) / var(X)."""
    if len(outcomes) != len(pre_experiment) or len(outcomes) < 3:
        raise ValueError("outcomes and covariates must be equal length and contain at least 3 rows")
    my, mx = _mean(outcomes), _mean(pre_experiment)
    var_x = _variance(pre_experiment)
    if var_x == 0:
        raise ValueError("pre-experiment covariate has zero variance")
    cov = sum((y - my) * (x - mx) for y, x in zip(outcomes, pre_experiment)) / (len(outcomes) - 1)
    theta = cov / var_x
    adjusted = [y - theta * (x - mx) for y, x in zip(outcomes, pre_experiment)]
    var_y = _variance(outcomes)
    var_adj = _variance(adjusted)
    return {
        "theta": theta,
        "adjusted": adjusted,
        "variance_before": var_y,
        "variance_after": var_adj,
        "variance_reduction": 0.0 if var_y == 0 else 1 - var_adj / var_y,
    }


def welch_difference(control: Sequence[float], treatment: Sequence[float]) -> dict[str, float]:
    diff = _mean(treatment) - _mean(control)
    se = math.sqrt(_variance(control) / len(control) + _variance(treatment) / len(treatment))
    z = 0.0 if se == 0 else diff / se
    return {"difference": diff, "standard_error": se, "z": z, "p_value": 2 * (1 - _NORMAL.cdf(abs(z)))}
