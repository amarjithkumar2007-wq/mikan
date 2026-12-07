"""Input and output distribution drift checks, reusing TF-IDF embeddings from ``mikan.data.retrieve``.

The live log is cut into consecutive windows of ``window`` samples, and each complete window is tested once against
the reference. At most ``max_windows`` are ever tested, each at ``alpha / max_windows`` (Holm-adjusted over the
checks inside it), so the chance of any false alarm over the life of the log is at most ``alpha`` however often the
monitor is run. A union bound is used because the windows share one reference, so their p-values are dependent.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from scipy import stats as sps

from ..data.retrieve import ngrams, tfidf
from ..distil.golden import stratum

WINDOW = 500
MAX_WINDOWS = 52
_STOP_AFTER = 20  # exceedances after which a permutation test is clearly not significant


@dataclass(frozen=True)
class DriftResult:
    """Embedding, length, and output-mix drift checks of one window with Holm-Bonferroni control."""

    alpha: float
    alarm: bool
    triggered: list[str]
    embedding: dict
    length: dict
    label_mix: dict | None

    def as_dict(self) -> dict:
        return asdict(self)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running_max
    return adjusted


def permutation_p(rows: np.ndarray, n_ref: int, stat: Callable[[np.ndarray], np.ndarray], n_perm: int,
                  rng: np.random.Generator) -> tuple[float, float]:
    """Observed statistic and permutation p-value. ``stat`` maps sums of the reference rows (one per line) to values.

    Stops early once ``_STOP_AFTER`` permutations reach the observed value (Besag and Clifford's sequential p-value,
    which stays valid), so undrifted windows need few of the many permutations a small alpha calls for.
    """
    obs = float(stat(rows[:n_ref].sum(axis=0, keepdims=True))[0])
    cut = obs - 1e-9 * max(1e-12, abs(obs))
    n, done, exceed = len(rows), 0, 0
    while done < n_perm:
        batch = min(256, n_perm - done)
        pick = np.zeros((batch, n))
        pick[:, :n_ref] = 1.0
        hits = np.flatnonzero(stat(rng.permuted(pick, axis=1) @ rows) >= cut)
        if exceed + len(hits) >= _STOP_AFTER:
            return obs, _STOP_AFTER / (done + int(hits[_STOP_AFTER - exceed - 1]) + 1)
        exceed += len(hits)
        done += batch
    return obs, (exceed + 1) / (n_perm + 1)


def embedding_drift(
    ref_texts: list[str],
    live_texts: list[str],
    n_perm: int = 400,
    seed: int = 0,
    proj_dim: int = 256,
) -> dict:
    """Two-sample TF-IDF embedding drift: cosine centroid distance, unseen-word share, and linear-MMD² test.

    The vocabulary and weights are fitted on both samples together. Fitted on the reference alone, they would treat
    the two samples differently (only live texts lose unseen words) and the test would reject without any drift.
    """
    if not ref_texts or not live_texts:
        raise ValueError("ref_texts and live_texts must be non-empty")
    n_ref, n_live = len(ref_texts), len(live_texts)
    docs = [ngrams(t) for t in [*ref_texts, *live_texts]]
    out = {"n_ref": n_ref, "n_live": n_live}
    seen = {t for d in docs[:n_ref] for t in d}
    live_terms = [t for d in docs[n_ref:] for t in d]
    oov = sum(t not in seen for t in live_terms) / len(live_terms) if live_terms else 0.0
    m, vocab, _ = tfidf(docs)
    if not vocab:
        return {**out, "vocab_size": 0, "centroid_cosine_distance": 0.0, "oov_share": oov, "mmd2": 0.0, "p_value": 1.0}

    mu_ref, mu_live = (np.asarray(x.mean(axis=0)).ravel() for x in (m[:n_ref], m[n_ref:]))
    norms = float(np.linalg.norm(mu_ref) * np.linalg.norm(mu_live))
    cos_dist = max(0.0, 1.0 - float(mu_ref @ mu_live) / norms) if norms else 0.0

    rng = np.random.default_rng(seed)
    if len(vocab) <= 512:
        z = m.toarray()
    else:
        # Johnson-Lindenstrauss Rademacher projection keeps permutation MMD² fast on large vocabularies.
        z = np.asarray(m @ (rng.choice((-1.0, 1.0), size=(len(vocab), proj_dim)) / math.sqrt(proj_dim)))
    total = z.sum(axis=0)

    def mmd2(ref_sum: np.ndarray) -> np.ndarray:
        return (((ref_sum / n_ref) - (total - ref_sum) / n_live) ** 2).sum(axis=1)

    obs, p = permutation_p(z, n_ref, mmd2, n_perm, rng)
    return {**out, "vocab_size": len(vocab), "centroid_cosine_distance": cos_dist, "oov_share": oov, "mmd2": obs,
            "p_value": p}


def length_drift(ref_texts: list[str], live_texts: list[str]) -> dict:
    """Two-sample Kolmogorov-Smirnov test on character input lengths."""
    if not ref_texts or not live_texts:
        raise ValueError("ref_texts and live_texts must be non-empty")
    ref_len = np.array([len(t) for t in ref_texts], dtype=float)
    live_len = np.array([len(t) for t in live_texts], dtype=float)
    res = sps.ks_2samp(ref_len, live_len)
    return {
        "ks_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "ref_median": float(np.median(ref_len)),
        "live_median": float(np.median(live_len)),
        "ref_p95": float(np.percentile(ref_len, 95)),
        "live_p95": float(np.percentile(live_len, 95)),
    }


def label_mix_drift(ref_preds: list[str], live_preds: list[str], task_schema: dict, n_perm: int = 400,
                    seed: int = 0) -> dict:
    """Chi-square permutation test (valid with rare categories) and total variation distance over output strata."""
    if not ref_preds or not live_preds:
        raise ValueError("ref_preds and live_preds must be non-empty")
    kind = task_schema["kind"]
    schema = task_schema["schema"] if kind == "json" else task_schema
    strata = [stratum(p, kind, schema) for p in [*ref_preds, *live_preds]]
    n_ref, n_live = len(ref_preds), len(live_preds)
    c_ref, c_live = Counter(strata[:n_ref]), Counter(strata[n_ref:])
    cats = sorted(set(strata))
    onehot = np.array([[float(s == c) for c in cats] for s in strata])
    total = onehot.sum(axis=0)
    expected = total * n_ref / len(strata)

    def chi2(ref_counts: np.ndarray) -> np.ndarray:  # the live row deviates by the same amount
        return ((ref_counts - expected) ** 2 / expected).sum(axis=1) * (1 + n_ref / n_live)

    obs, p = permutation_p(onehot, n_ref, chi2, n_perm, np.random.default_rng(seed))
    shifts = [{"category": c, "ref_share": c_ref[c] / n_ref, "live_share": c_live[c] / n_live,
               "diff": c_live[c] / n_live - c_ref[c] / n_ref} for c in cats]
    return {
        "n_categories": len(cats),
        "tvd": 0.5 * sum(abs(r["diff"]) for r in shifts),
        "chi2": obs,
        "p_value": p,
        "top_shifts": sorted(shifts, key=lambda r: -abs(r["diff"]))[:5],
    }


def check_drift(
    ref_texts: list[str],
    live_texts: list[str],
    ref_preds: list[str] | None = None,
    live_preds: list[str] | None = None,
    task_schema: dict | None = None,
    alpha: float = 0.05,
    n_perm: int = 400,
    seed: int = 0,
) -> DriftResult:
    """One look: embedding, length, and optional output-mix drift checks with Holm-Bonferroni correction."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    checks = {"embedding": embedding_drift(ref_texts, live_texts, n_perm=n_perm, seed=seed),
              "length": length_drift(ref_texts, live_texts)}
    if ref_preds is not None and live_preds is not None and task_schema is not None:
        checks["label_mix"] = label_mix_drift(ref_preds, live_preds, task_schema, n_perm=n_perm, seed=seed)
    for c, p in zip(checks.values(), holm_adjust([c["p_value"] for c in checks.values()])):
        c["adjusted_p"] = p
    triggered = [name for name, c in checks.items() if c["adjusted_p"] <= alpha]
    return DriftResult(alpha=alpha, alarm=bool(triggered), triggered=triggered, embedding=checks["embedding"],
                       length=checks["length"], label_mix=checks.get("label_mix"))


def windowed_drift(
    ref_texts: list[str],
    live_texts: list[str],
    ref_preds: list[str] | None = None,
    live_preds: list[str] | None = None,
    task_schema: dict | None = None,
    alpha: float = 0.05,
    window: int = WINDOW,
    max_windows: int = MAX_WINDOWS,
    n_perm: int | None = None,
    seed: int = 0,
) -> dict:
    """Test every complete window of the live log once. An alarm stays on until a new log is started."""
    if window < 20 or max_windows < 1:
        raise ValueError("window must be at least 20 and max_windows at least 1")
    look_alpha = alpha / max_windows
    needed = math.ceil(3 / look_alpha)  # below this no permutation p-value could pass the Holm-adjusted threshold
    n_perm = 2 * needed if n_perm is None else n_perm
    if n_perm < needed:
        raise ValueError(f"{n_perm} permutations cannot reach alpha {look_alpha:.2g} per window; use at least {needed}")
    complete = len(live_texts) // window
    results = []
    for i in range(min(complete, max_windows)):
        part = slice(i * window, (i + 1) * window)
        r = check_drift(ref_texts, live_texts[part], ref_preds, live_preds[part] if live_preds else None, task_schema,
                        alpha=look_alpha, n_perm=n_perm, seed=seed + i)
        results.append({"window": i, "first": part.start, "last": part.stop - 1, **r.as_dict()})
    alarms = [r for r in results if r["alarm"]]
    return {
        "alpha": alpha, "window": window, "max_windows": max_windows, "alpha_per_window": look_alpha,
        "tested": len(results), "untested_samples": len(live_texts) - len(results) * window,
        "exhausted": complete > max_windows, "alarm": bool(alarms),
        "triggered": sorted({t for r in alarms for t in r["triggered"]}), "windows": results,
    }
