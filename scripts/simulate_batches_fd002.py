import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from datetime import date, timedelta

DATA_PATH = Path("data/cmapss_fd002.parquet")
REGIME_MODEL_PATH = Path("data/reference/regime_model.pkl")  # if you don't have this, tell Ruby
OUT_DIR = Path("data/batches")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)

SENSORS = [f"s{i}" for i in range(1, 22)]

def add_regime(df, model):
    df = df.copy()
    df["regime"] = model.predict(df[["op1","op2","op3"]])
    return df

def sample_rows(df, n_rows=6000):
    # sample rows uniformly (simple “daily ingestion” proxy)
    if n_rows > len(df):
        n_rows = len(df)
    return df.sample(n=n_rows, random_state=SEED).reset_index(drop=True)

def fit_simple_rul_model(ref_df):
    # a lightweight baseline model to create y_pred so concept drift is visible
    from sklearn.ensemble import RandomForestRegressor

    X = ref_df[["op1","op2","op3"] + SENSORS]
    y = ref_df["RUL"]
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1,
        max_depth=12
    )
    model.fit(X, y)
    return model

def main():
    df = pd.read_parquet(DATA_PATH)

    # Load regime model
    if not REGIME_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {REGIME_MODEL_PATH}. Rebuild reference with the scaled regime_model.pkl."
        )
    regime_model = joblib.load(REGIME_MODEL_PATH)

    # Build a reference slice for predictions (healthy baseline)
    ref = df[df["cycle"] <= 30].copy()
    ref = ref.dropna(subset=SENSORS)  # keep simple for RF
    rul_model = fit_simple_rul_model(ref)

    # Create 5 "days"
    start = date.today()
    days = [
        ("NORMAL", None),
        ("INCIDENT_A_REGIME_SHIFT", "A"),
        ("INCIDENT_B_S7_BIAS", "B"),
        ("INCIDENT_C_S12_NOISE_MISSING", "C"),
        ("INCIDENT_D_CONCEPT_DRIFT", "D"),
    ]

    # Pre-compute full dataframe regimes
    df = add_regime(df, regime_model)

    # Baseline regime distribution (from healthy ref)
    ref_reg = add_regime(ref, regime_model)
    base_dist = ref_reg["regime"].value_counts(normalize=True)

    for i, (incident_type, code) in enumerate(days):
        batch_date = (start + timedelta(days=i)).isoformat()

        # Start from a fresh random sample
        batch = sample_rows(df, n_rows=6000)
        batch["batch_date"] = batch_date
        batch["incident_type"] = incident_type

        # ---- Incident A: regime mix shift ----
        if code == "A":
            # Identify a "target" regime to upweight (choose the largest regime in baseline)
            target_regime = int(base_dist.idxmax())
            # Oversample target regime to increase its share ~ +40% relative
            cur_dist = batch["regime"].value_counts(normalize=True)
            cur_share = float(cur_dist.get(target_regime, 0.0))
            desired_share = min(cur_share + 0.40, 0.95)

            # Construct new batch by mixing extra rows from target regime
            target_pool = df[df["regime"] == target_regime]
            non_target = batch[batch["regime"] != target_regime]

            n_total = len(batch)
            n_target_desired = int(desired_share * n_total)
            n_non_target = n_total - n_target_desired

            new_target = target_pool.sample(n=n_target_desired, random_state=SEED)
            new_non_target = non_target.sample(n=min(n_non_target, len(non_target)), random_state=SEED)

            batch = pd.concat([new_target, new_non_target], ignore_index=True).sample(frac=1.0, random_state=SEED)
            batch["batch_date"] = batch_date
            batch["incident_type"] = incident_type

        # ---- Incident B: sensor bias on s7 ----
        if code == "B":
            s = batch["s7"]
            shift = 0.30 * float(s.std())
            batch["s7"] = s + shift

        # ---- Incident C: noise + missing spike on s12 ----
        if code == "C":
            s = batch["s12"]
            noise = np.random.normal(0.0, 0.50 * float(s.std()), size=len(batch))
            batch["s12"] = s + noise
            # 12% missing
            mask = np.random.rand(len(batch)) < 0.12
            batch.loc[mask, "s12"] = np.nan

        # ---- Incident D: concept drift (break relationship for prediction) ----
        # We keep X distribution mostly similar but corrupt key sensor used by model
        if code == "D":
            # perturb s4 in a regime-specific way (simulates changed degradation behavior)
            r = batch["regime"]
            batch["s4"] = batch["s4"] + (r == r.mode().iloc[0]).astype(float) * (0.6 * float(batch["s4"].std()))

        # Add y_pred (for drift on predictions)
        # Fill missing sensors for prediction (simple median fill per batch)
        X = batch[["op1","op2","op3"] + SENSORS].copy()
        X = X.fillna(X.median(numeric_only=True))
        batch["y_pred"] = rul_model.predict(X)

        # Ensure regime column exists (after any resampling)
        if "regime" not in batch.columns:
            batch = add_regime(batch, regime_model)

        out_path = OUT_DIR / f"{batch_date}.parquet"
        batch.to_parquet(out_path, index=False)
        print("✅ wrote", out_path, "incident:", incident_type, "rows:", len(batch))

if __name__ == "__main__":
    main()
