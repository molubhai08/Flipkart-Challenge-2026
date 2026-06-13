# Flipkart Gridlock Challenge 2026 — Urban Demand Prediction

**Best LB Score: 94.50** | Metric: `max(0, 100 * R²(actual, predicted))`

Geospatial demand forecasting for urban traffic zones using LightGBM with OOF target encoding, spatial neighbor features, historical demand priors, and Optuna hyperparameter tuning.

---

## Problem

Predict passenger demand for geohash6 cells at specific 15-minute time slots on day 49 (hours 2–13), given training data from day 48 (all 24h) and day 49 (hours 0–2).

- **Train:** 77,299 rows — geohash, day, timestamp, RoadType, NumberofLanes, LargeVehicles, Landmarks, Temperature, Weather, demand
- **Test:** 41,778 rows — same features without demand

---

## Scoreboard

| Version | LB Score | Key addition |
|---|---|---|
| v17 | 91.58 | Covariate shift importance weighting |
| v18 | 91.72 | Historical geo/slot mean priors |
| v19 | 92.91 | DOW features + geo×DOW mean |
| v20 | 93.36 | geo×slot mean, DOW×slot mean |
| v21 | 94.14 | geo×DOW×slot three-way interaction |
| v22 | 94.05 | neighbor geo×slot (hurt, reverted) |
| v23 | 94.27 | Optuna re-tune (num_leaves 124→456) |
| v24 | **94.50** | geo×slot std + geo trend |
| v25 | 94.49 | geo×slot trend (flat, noise) |

---

## Approach

### Feature Engineering

**OOF Target Encoding (per fold, zero leakage)**
- `geo_mean` — per-geohash mean demand, leave-one-out encoded
- `geo_std` — per-geohash demand std
- `slot_mean` — per-time_slot mean
- `day_mean`, `day_std` — per-day stats
- `neighbor_geo_mean` — Queen-contiguity 8-cell spatial lag (OOF)

**Temporal Features**
- `hour`, `time_slot` (15-min bucket 0–95), `dow` ((day−1) % 7)
- `is_peak_morning`, `is_peak_evening`, `is_night`

**Spatial**
- `lat`, `lon` — decoded from geohash6 via pygeohash
- `neighbor_geo_mean_hist` — spatial lag from stable priors

**Historical Demand Priors** (precomputed stable baselines)
- `geo_mean_hist`, `geo_mean_hist_tw` — per-geohash all-hours / test-window mean
- `slot_mean_hist` — per-slot mean (~40× more stable than OOF version)
- `geo_std_hist` — per-geohash demand std
- `dow_mean_hist` — per-DOW mean (Thu highest, Sat lowest)
- `geo_dow_mean` — per-geohash × DOW mean (ranked 3rd by gain)
- `geo_slot_mean_hist` — per-geohash × slot mean (r=0.882, "holy grail" feature)
- `dow_slot_mean_hist` — per-DOW × slot mean
- `geo_dow_slot_mean_hist` — three-way interaction with sparse-cell fallback chain
- `geo_slot_std_hist` — per-geohash × slot demand std
- `geo_trend_hist` — OLS demand trend slope per geohash over time

### Model

LightGBM `regression_l2`, 5-fold KFold, early stopping (patience=100).

Optuna-tuned params (100 TPE trials, 3-fold CV, seeded with known good params):
```
learning_rate     : 0.01445
num_leaves        : 456      # critical — 3.7x increase from baseline
max_depth         : 9
feature_fraction  : 0.402
bagging_fraction  : 0.708
lambda_l1         : 2.4e-05
```

### Key Learnings

- `geo_dow_slot_mean_hist` was the star feature — knowing that *this location on a Sunday at 8am* has specific demand patterns was the biggest signal
- `num_leaves=456` was the critical tuning finding — the model was capacity-constrained at 124
- Ensemble of v21+v20+v19 hurt (older models became noise relative to v21)
- Spatial GroupKFold is catastrophic — geo_mean dies without the target geohash in training
- training.csv days 48+ must not be used for hist stats (test row leakage confirmed)

---

## Files

```
gridlock-2026/
├── README.md                   # this file
├── task.txt                    # original problem statement
├── approach.txt                # detailed feature engineering & methodology writeup
├── solution_v24.py             # full training pipeline — LB 94.50 (best)
├── submission_final.py         # standalone inference (no external data needed)
├── extract_lookups.py          # run once to generate lookup_tables.json
├── training.ipynb              # Optuna hyperparameter tuning (Colab-ready)
└── submission_v24.csv          # best predictions
```

---

## Reproduce

```bash
pip install lightgbm pygeohash scikit-learn pandas numpy optuna

# Step 1 — generate lookup tables from training.csv (run once)
python extract_lookups.py          # outputs lookup_tables.json

# Step 2 — train and generate best submission (LB 94.50)
python solution_v24.py             # outputs submission_v24.csv

# Standalone — no training.csv needed (uses embedded priors)
python submission_final.py         # outputs submission_final.csv
```

---

## References

- Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS 2017*
- Akiba, T. et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD 2019*
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes. *ACM SIGKDD Explorations*
- Tobler, W. (1970). A Computer Movie Simulating Urban Growth in the Detroit Region. *Economic Geography* (First Law of Geography)
- Sugiyama, M. et al. (2008). Direct Importance Estimation with Model Selection. *NeurIPS 2008*
