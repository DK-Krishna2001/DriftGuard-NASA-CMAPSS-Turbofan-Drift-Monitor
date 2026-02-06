from driftguard.diagnosis.root_cause import diagnose_day

def recommend_action(batch_date: str) -> str:
    diagnosis = diagnose_day(batch_date)

    if "Regime mix shift" in diagnosis:
        return "ACTION: MONITOR (regime mix shift). Retrain only if model metrics degrade."

    if "Sensor bias" in diagnosis:
        return "ACTION: DATA QUALITY ALERT (check sensor calibration). Do NOT retrain yet."

    if "Data quality issue" in diagnosis:
        return "ACTION: PIPELINE ALERT (missing/noise). Fix ingestion/telemetry. Do NOT retrain yet."

    if "Concept drift" in diagnosis:
        return "ACTION: RETRAIN / RECALIBRATE model (concept drift detected)."

    return "ACTION: INVESTIGATE (mixed signals)."
