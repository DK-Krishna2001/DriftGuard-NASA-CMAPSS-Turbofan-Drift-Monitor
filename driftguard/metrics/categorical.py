from __future__ import annotations

from typing import Dict
import numpy as np
from scipy.spatial.distance import jensenshannon


def _severity(score: float) -> str:
    if score >= 0.15:
        return "severe"
    if score >= 0.05:
        return "watch"
    return "none"


def js_divergence(ref_counts: dict, cur_counts: dict, eps: float = 1e-12) -> Dict:
    """
    Jensen–Shannon divergence on discrete distributions (e.g., regimes).
    Input: dict mapping category -> count (or probability).
    """
    keys = sorted(set(ref_counts.keys()) | set(cur_counts.keys()))
    ref = np.array([ref_counts.get(k, 0.0) for k in keys], dtype=float)
    cur = np.array([cur_counts.get(k, 0.0) for k in keys], dtype=float)

    # If these are counts, normalize to probabilities
    ref = ref / max(ref.sum(), eps)
    cur = cur / max(cur.sum(), eps)

    score = float(jensenshannon(ref, cur, base=2.0) ** 2)  # JS divergence (not distance)
    return {"score": score, "p_value": None, "severity": _severity(score), "details": {"keys": keys, "ref": ref.tolist(), "cur": cur.tolist()}}
