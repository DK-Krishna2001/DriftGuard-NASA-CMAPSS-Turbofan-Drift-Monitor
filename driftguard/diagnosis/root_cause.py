import sqlite3
import pandas as pd

DB_PATH = "data/driftguard.db"

def diagnose_day(batch_date: str) -> str:
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT feature, metric, score, severity
        FROM drift_results
        WHERE batch_date = ?
    """, con, params=(batch_date,))
    con.close()

    severe = df[df["severity"] == "severe"]

    sensor_severe = severe[severe["feature"].str.startswith("s")]
    n_sensors = sensor_severe["feature"].nunique()

    s7_drift = "s7" in sensor_severe["feature"].values
    s12_drift = "s12" in sensor_severe["feature"].values

    # ---- Pattern logic ----

    # Many sensors drift → regime/context change
    if n_sensors >= 12:
        return "Likely ROOT CAUSE: Regime mix shift (operating conditions changed)."

    # Single sensor specific cases
    if s7_drift and n_sensors <= 3:
        return "Likely ROOT CAUSE: Sensor bias (s7 calibration issue)."

    if s12_drift and n_sensors <= 3:
        return "Likely ROOT CAUSE: Data quality issue (noise/missing in s12)."

    # Concept drift: very few sensors drift, but not s7/s12
    if 1 <= n_sensors <= 4 and not s7_drift and not s12_drift:
        return "Likely ROOT CAUSE: Concept drift (sensor→RUL relationship changed)."

    return "Mixed drift signals — requires investigation."
