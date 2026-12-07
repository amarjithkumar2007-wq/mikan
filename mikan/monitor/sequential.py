"""Anytime-valid sequential testing for student-API disagreement.

Re-running a fixed-sample hypothesis test every week inflates false alarms. A nonnegative
mixture supermartingale (e-process) stays valid at every stopping time under Ville's inequality:

    P_{p <= p0}(exists t >= 1 : E_t >= 1 / alpha) <= alpha.

One e-process over the whole history would be slow to notice a change after a long healthy period, whose evidence
for H0 it must first overcome. So a new e-process starts every ``RESTART`` samples, and the test uses their average
with fixed weights that sum to 1 over all starts. That average is itself an e-process, so the bound above still holds
over the whole life of the log, while a late change costs only the logarithm of its start's weight.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy.special import betaln, logsumexp
from scipy.stats import beta as beta_dist

RESTART = 50  # samples between the starts of successive e-processes


@dataclass(frozen=True)
class SequentialResult:
    """Outcome of an anytime-valid sequential test at step ``n``."""

    n: int
    disagreements: int
    rate: float
    baseline: float
    alpha: float
    e_value: float
    threshold: float
    alarm: bool
    ci_low: float
    ci_high: float
    strongest_start: int  # sample index where the strongest e-process began: a rough change point after an alarm

    def as_dict(self) -> dict:
        return asdict(self)


def _log_mixture(k: np.ndarray, n: np.ndarray, baseline: float, grid_size: int = 25) -> np.ndarray:
    """Log mixture likelihood ratio of H1: p > baseline to H0: p <= baseline, for k disagreements in n samples."""
    if not 0.0 <= baseline < 1.0:
        raise ValueError(f"baseline must be in [0, 1), got {baseline}")
    p0 = max(baseline, 1e-4)
    if p0 >= 0.999:
        return np.zeros(len(k))
    upper = min(0.999, p0 + 0.5)
    alts = np.linspace(min(p0 + 0.005, upper), upper, grid_size)
    log_l = np.outer(k, np.log(alts / p0)) + np.outer(n - k, np.log((1.0 - alts) / (1.0 - p0)))
    return logsumexp(log_l, axis=1) - math.log(grid_size)


def restarted_log_evalue(indicators: Sequence[bool | int], baseline: float) -> tuple[float, int]:
    """Log of the weighted average of e-processes started every ``RESTART`` samples, and the strongest one's start."""
    x = np.asarray(indicators, dtype=bool).astype(np.int64)
    if x.size == 0:
        return 0.0, 0
    total = np.concatenate([[0], np.cumsum(x)])
    starts = np.arange(0, x.size, RESTART)
    log_e = _log_mixture(total[-1] - total[starts], x.size - starts, baseline)
    j = np.arange(starts.size)
    weighted = log_e - np.log((j + 1.0) * (j + 2.0))  # weights 1/2, 1/6, 1/12, ... sum to 1 over all starts
    later = -math.log(starts.size + 1)  # weight of the starts still to come, each with e-value 1
    return float(logsumexp(np.append(weighted, later))), int(starts[np.argmax(weighted)])


def upper_bound(disagreements: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper bound: a baseline rate estimated on ``n`` items is not known exactly."""
    if n < 1 or not 0 <= disagreements <= n:
        raise ValueError(f"invalid counts: disagreements={disagreements}, n={n}")
    return 1.0 if disagreements == n else float(beta_dist.ppf(1 - alpha, disagreements + 1, n - disagreements))


def confidence_sequence(disagreements: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Time-uniform (1 - alpha) confidence sequence via a Uniform(0, 1) mixture e-process."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n == 0:
        return 0.0, 1.0
    if disagreements < 0 or disagreements > n:
        raise ValueError(f"invalid counts: disagreements={disagreements}, n={n}")

    k = disagreements
    if k == 0:
        return 0.0, float(1.0 - (alpha / (n + 1)) ** (1.0 / n))
    if k == n:
        return float((alpha / (n + 1)) ** (1.0 / n)), 1.0

    log_thresh = math.log(1.0 / alpha)
    log_beta = float(betaln(k + 1, n - k + 1))
    p_hat = k / n

    def log_e(p: float) -> float:
        return log_beta - (k * math.log(p) + (n - k) * math.log(1.0 - p))

    # Below p_hat, log_e decreases monotonically from +inf to <= 0.
    lo, hi = 1e-12, p_hat
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if log_e(mid) > log_thresh:
            lo = mid
        else:
            hi = mid
    ci_low = hi

    # Above p_hat, log_e increases monotonically from <= 0 to +inf.
    lo, hi = p_hat, 1.0 - 1e-12
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if log_e(mid) > log_thresh:
            hi = mid
        else:
            lo = mid
    ci_high = lo
    return float(ci_low), float(ci_high)


def sequential_test(indicators: Sequence[bool | int], baseline: float, alpha: float = 0.05) -> SequentialResult:
    """The sequential test of H0: disagreement rate <= ``baseline``, on all the 0/1 indicators so far, in order."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(indicators)
    k = sum(bool(x) for x in indicators)
    log_e, start = restarted_log_evalue(indicators, baseline)
    lo, hi = confidence_sequence(k, n, alpha)
    return SequentialResult(
        n=n,
        disagreements=k,
        rate=k / n if n else 0.0,
        baseline=baseline,
        alpha=alpha,
        e_value=math.exp(min(log_e, 700.0)),
        threshold=1.0 / alpha,
        alarm=log_e >= -math.log(alpha),
        ci_low=lo,
        ci_high=hi,
        strongest_start=start,
    )


def sequential_trajectory(
    indicators: Sequence[bool | int],
    baseline: float,
    alpha: float = 0.05,
    batch_size: int = 1,
) -> list[SequentialResult]:
    """Replay a stream of disagreement indicators (0/1) in batches and return the result at each look."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    n = len(indicators)
    looks = [*range(batch_size, n, batch_size), *([n] if n else [])]
    return [sequential_test(indicators[:i], baseline, alpha) for i in looks]
