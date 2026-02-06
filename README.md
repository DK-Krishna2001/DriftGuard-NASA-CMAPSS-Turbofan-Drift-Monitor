# DriftGuard — CMAPSS Turbofan Drift Monitoring & Root-Cause Diagnosis
DriftGuard is an end-to-end AI/ML monitoring system built on the NASA CMAPSS FD002 turbofan engine degradation dataset.
It goes beyond “PSI > threshold” and answers the two questions real ML systems must handle:

- Why did drift happen?
- What should we do about it?

This project demonstrates production-grade drift monitoring, root-cause diagnosis, and an action engine with an interactive Streamlit dashboard.

# What makes this project unique
Most student projects stop at computing PSI or KS.

DriftGuard implements the full monitoring lifecycle:
| Capability                                          | Implemented |
| --------------------------------------------------- | ----------- |
| Feature drift metrics (PSI, KS, Wasserstein)        | ✅           |
| Regime / operating condition drift (Jensen–Shannon) | ✅           |
| Prediction drift                                    | ✅           |
| Root-cause diagnosis (pattern-based)                | ✅           |
| Action engine (retrain vs investigate vs ignore)    | ✅           |
| Persistent drift history (SQLite)                   | ✅           |
| Incident simulation for demonstration               | ✅           |
| Interactive monitoring dashboard (Streamlit)        | ✅           |

# Dataset
## NASA CMAPSS FD002 — Turbofan Engine Degradation Simulation
Why FD002?
- Multiple operating regimes (critical for realistic drift)
- 21 sensor channels
- Remaining Useful Life (RUL) target
- Perfect for demonstrating regime-aware drift and concept drift

# System Architecture
```bash
                    ┌──────────────────────────┐
                    │  NASA CMAPSS FD002 Data │
                    └─────────────┬────────────┘
                                  │
                                  ▼
                 ┌────────────────────────────────┐
                 │ Reference Builder (Step 3)    │
                 │ - Healthy baseline (cycle≤30) │
                 │ - Regime model (KMeans)      │
                 │ - Sensor statistics          │
                 └─────────────┬────────────────┘
                               │
                               ▼
                 ┌────────────────────────────────┐
                 │ Batch Simulator (Step 4)      │
                 │ 5 daily batches with incidents│
                 └─────────────┬────────────────┘
                               │
                               ▼
                 ┌────────────────────────────────┐
                 │ Drift Metrics Engine (Step 5) │
                 │ PSI • KS • Wasserstein • JS   │
                 └─────────────┬────────────────┘
                               │
                               ▼
                 ┌────────────────────────────────┐
                 │ SQLite Drift Store            │
                 │ data/driftguard.db           │
                 └─────────────┬────────────────┘
                               │
                               ▼
        ┌───────────────────────────────┬───────────────────────────────┐
        ▼                               ▼
┌─────────────────────┐       ┌──────────────────────────┐
│ Root Cause Diagnosis│       │ Action Engine            │
│ Pattern recognition │       │ Retrain / Monitor / Fix │
└─────────────┬───────┘       └──────────────┬──────────┘
              │                               │
              └───────────────┬───────────────┘
                              ▼
                 ┌──────────────────────────┐
                 │ Streamlit Dashboard     │
                 │ http://localhost:8502  │
                 └──────────────────────────┘

```
# DriftGuard pipeline
```bash
CMAPSS FD002 Data
        │
        ▼
Reference Builder (healthy baseline, regime model, stats)
        │
        ▼
Batch Simulator (5 daily incidents)
        │
        ▼
Drift Metrics Engine
(PSI, KS, Wasserstein, JS, Prediction)
        │
        ▼
SQLite Drift History (data/driftguard.db)
        │
        ▼
Root Cause Diagnosis
        │
        ▼
Action Engine
        │
        ▼
Streamlit Dashboard (http://localhost:8502)

```

# Experiment Results (What DriftGuard Detects)

```bash
Date	      Injected                Incident	                      What DriftGuard Observed	Diagnosis	Action
2026-02-05	Normal	                No major drift	                Mixed / Normal	          Investigate (baseline)
2026-02-06	Regime mix shift	      Almost all sensors severe PSI/W	Regime shift	            Monitor
2026-02-07	Sensor bias (s7)	      Only s7 severe	                Sensor issue	            Check calibration
2026-02-08	Noise + missing (s12)	  Only s12 severe	                Data quality	            Fix pipeline
2026-02-09	Concept drift	          Few sensors (s4) severe	        Concept drift	            Retrain model
```
# Key observation
- Regime drift → many sensors drift together
- Sensor drift → single sensor spikes
- Data quality → missing/noise pattern
- Concept drift → small feature set, not global shift
This pattern-based reasoning is what real monitoring systems use.

# Drift Metrics Implemented
## Numeric (per sensor)
- PSI using reference quantile bins
- KS Test with statistic + p-value
- Wasserstein distance normalized by reference std

## Categorical
- Jensen–Shannon divergence for regime distribution

## Prediction
- Drift on y_pred distribution

## All metrics return:
```bash
{ score, p_value, severity, details }
```
# Root-Cause Diagnosis Engine
DriftGuard doesn’t just say “drift happened”.

It recognizes patterns:
- Many sensors drift → Regime mix shift
- Only s7 drifts → Sensor calibration
- Only s12 drifts → Data pipeline issue
- Few sensors drift, not s7/s12 → Concept drift

# Persistent Storage
All drift results are stored in:
```bash
data/driftguard.db (SQLite)
```
Enables:
- Historical analysis
- Dashboard visualization
- Reporting

# Streamlit Dashboard
Run:
```bash
PYTHONPATH=. streamlit run app/streamlit_app.py --server.port 8502
```
Open in browser:
```bash
http://localhost:8502
```
Dashboard features:
- Incident timeline
- Drift leaderboard
- Feature trend plots
- Root cause + recommended action
- One-click Markdown report export

# Tools & Technologies
- Python
- Pandas, NumPy
- Scikit-learn
- SciPy
- Streamlit
- SQLite
- Git / GitHub

# Why this is not a “PSI project”
## Most projects:

“PSI > threshold ⇒ alert”

## DriftGuard:

“PSI/KS/W/JS patterns ⇒ explain drift ⇒ decide action”

This is the difference between metrics and monitoring.
