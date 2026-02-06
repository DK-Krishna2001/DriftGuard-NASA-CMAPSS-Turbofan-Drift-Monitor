import pandas as pd
import numpy as np
from pathlib import Path
import json
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

DATA_PATH = Path("data/cmapss_fd002.parquet")
REF_DIR = Path("data/reference")
REF_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_PATH)

# Healthy baseline = first 30 cycles PER ENGINE
healthy = df[df["cycle"] <= 30].copy()

# ---- Regime model: scale -> kmeans (prevents numerical issues) ----
X = healthy[["op1", "op2", "op3"]].to_numpy()
if not np.isfinite(X).all():
    raise ValueError("Non-finite values in op settings.")

regime_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=10)),
    ]
)

healthy["regime"] = regime_model.fit_predict(healthy[["op1", "op2", "op3"]])
joblib.dump(regime_model, REF_DIR / "regime_model.pkl")

# ---- Reference statistics for sensors ----
sensor_cols = [f"s{i}" for i in range(1, 22)]
stats = {}

for col in sensor_cols:
    series = healthy[col].dropna()
    hist, bin_edges = np.histogram(series, bins=30, density=True)
    stats[col] = {
        "mean": float(series.mean()),
        "std": float(series.std()),
        "hist": hist.tolist(),
        "bins": bin_edges.tolist(),
        "missing_rate": float(healthy[col].isna().mean()),
    }

# Baseline regime distribution (needed for Incident A validation)
regime_dist = healthy["regime"].value_counts(normalize=True).sort_index()
stats["_baseline_regime_dist"] = {int(k): float(v) for k, v in regime_dist.items()}

with open(REF_DIR / "reference_stats.json", "w") as f:
    json.dump(stats, f, indent=2)

print("✅ Reference built at data/reference/")
print("Files:")
print("- regime_model.pkl (scaler + kmeans)")
print("- reference_stats.json")
print("Baseline regime dist:", stats["_baseline_regime_dist"])
