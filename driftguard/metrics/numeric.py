from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance


def _severity_from_thresholds(score: float, watch: float, severe: float) -> str:
    if score >= severe:
        return "severe"
    if score >= watch:
        return "watch"
    return "none"


def psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> Dict:
    """
    Population Stability Index using reference quantile bins.
    Returns dict with score and severity.
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return {"score": float("nan"), "p_value": None, "severity": "none", "details": {"reason": "empty"}}

    # Reference quantile bin edges
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(ref, qs)

    # Make edges strictly increasing (handle duplicates)
    edges = np.unique(edges)
    if len(edges) < 3:
        # Not enough unique values to bin
        return {"score": 0.0, "p_value": None, "severity": "none", "details": {"reason": "degenerate_bins"}}

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_perc = ref_counts / max(ref_counts.sum(), 1)
    cur_perc = cur_counts / max(cur_counts.sum(), 1)

    # Avoid zeros
    ref_perc = np.clip(ref_perc, eps, 1)
    cur_perc = np.clip(cur_perc, eps, 1)

    score = float(np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc)))
    severity = _severity_from_thresholds(score, watch=0.1, severe=0.2)

    return {
        "score": score,
        "p_value": None,
        "severity": severity,
        "details": {"bins": edges.tolist(), "ref_perc": ref_perc.tolist(), "cur_perc": cur_perc.tolist()},
    }


def ks(ref: np.ndarray, cur: np.ndarray) -> Dict:
    """
    Two-sample KS test. Score is KS statistic; includes p-value.
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return {"score": float("nan"), "p_value": None, "severity": "none", "details": {"reason": "empty"}}

    res = ks_2samp(ref, cur, alternative="two-sided", mode="auto")
    score = float(res.statistic)
    p = float(res.pvalue)

    # Severity based on effect size (statistic)
    severity = _severity_from_thresholds(score, watch=0.10, severe=0.20)

    return {"score": score, "p_value": p, "severity": severity, "details": {}}


def wasserstein(ref: np.ndarray, cur: np.ndarray, eps: float = 1e-9) -> Dict:
    """
    Wasserstein distance normalized by reference std to make scores comparable.
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return {"score": float("nan"), "p_value": None, "severity": "none", "details": {"reason": "empty"}}

    dist = float(wasserstein_distance(ref, cur))
    ref_std = float(np.std(ref)) + eps
    score = dist / ref_std

    severity = _severity_from_thresholds(score, watch=0.10, severe=0.25)

    return {"score": float(score), "p_value": None, "severity": severity, "details": {"raw": dist, "ref_std": ref_std}}
