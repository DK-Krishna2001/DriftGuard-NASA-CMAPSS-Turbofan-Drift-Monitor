import json
import pandas as pd
import numpy as np
from glob import glob

from driftguard.metrics.numeric import psi, ks, wasserstein
from driftguard.metrics.categorical import js_divergence
from driftguard.metrics.prediction import prediction_drift
from driftguard.storage.sqlite import connect, upsert_rows

SENSORS = [f"s{i}" for i in range(1, 22)]

def main():
    files = sorted(glob("data/batches/*.parquet"))
    if not files:
        raise FileNotFoundError("No batch files found in data/batches/")

    # Reference = NORMAL day (first batch)
    ref_df = pd.read_parquet(files[0])
    ref_date = ref_df["batch_date"].iloc[0] if "batch_date" in ref_df.columns else files[0]
    print("Reference day:", ref_date)

    con = connect()

    for f in files:
        df = pd.read_parquet(f)
        batch_date = str(df["batch_date"].iloc[0]) if "batch_date" in df.columns else f

        rows = []

        # --- Feature drift for sensors ---
        for col in SENSORS:
            r = ref_df[col].to_numpy()
            c = df[col].to_numpy()

            res_psi = psi(r, c, n_bins=10)
            rows.append({"batch_date": batch_date, "feature": col, "metric": "psi", **_row_payload(res_psi)})

            res_ks = ks(r, c)
            rows.append({"batch_date": batch_date, "feature": col, "metric": "ks", **_row_payload(res_ks)})

            res_w = wasserstein(r, c)
            rows.append({"batch_date": batch_date, "feature": col, "metric": "wasserstein", **_row_payload(res_w)})

        # --- Regime distribution drift ---
        if "regime" in df.columns and "regime" in ref_df.columns:
            ref_counts = ref_df["regime"].value_counts().to_dict()
            cur_counts = df["regime"].value_counts().to_dict()
            res_js = js_divergence(ref_counts, cur_counts)
            rows.append({"batch_date": batch_date, "feature": "regime", "metric": "js", **_row_payload(res_js)})

        # --- Prediction drift ---
        if "y_pred" in df.columns and "y_pred" in ref_df.columns:
            res_pred = prediction_drift(ref_df["y_pred"].to_numpy(), df["y_pred"].to_numpy())
            rows.append({"batch_date": batch_date, "feature": "y_pred", "metric": "pred_drift", **_row_payload(res_pred)})

        upsert_rows(con, rows)
        print("✅ stored drift for", batch_date, "rows:", len(rows))

    con.close()
    print("Done. DB: data/driftguard.db")

def _row_payload(res):
    return {
        "score": float(res["score"]) if res["score"] == res["score"] else None,
        "p_value": float(res["p_value"]) if res.get("p_value") is not None else None,
        "severity": res["severity"],
        "details_json": json.dumps(res.get("details", {})),
    }

if __name__ == "__main__":
    main()
