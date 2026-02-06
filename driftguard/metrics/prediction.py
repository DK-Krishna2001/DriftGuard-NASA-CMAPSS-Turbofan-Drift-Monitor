from __future__ import annotations

from typing import Dict
import numpy as np
from .numeric import psi, ks, wasserstein


def prediction_drift(ref_pred: np.ndarray, cur_pred: np.ndarray) -> Dict:
    """
    Compute drift metrics on y_pred. Returns a combined summary.
    """
    p = psi(ref_pred, cur_pred, n_bins=10)
    k = ks(ref_pred, cur_pred)
    w = wasserstein(ref_pred, cur_pred)

    # Simple combined severity: max of the three
    order = {"none": 0, "watch": 1, "severe": 2}
    sev = max([p["severity"], k["severity"], w["severity"]], key=lambda s: order[s])

    return {
        "score": float(max(p["score"], k["score"], w["score"])),
        "p_value": k.get("p_value", None),
        "severity": sev,
        "details": {"psi": p, "ks": k, "wasserstein": w},
    }
