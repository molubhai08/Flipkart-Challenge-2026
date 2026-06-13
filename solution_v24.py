# -*- coding: utf-8 -*-
"""solution_v24.py

# solution_v24 — Urban Demand Prediction
**Based on: solution_v23 (LB 94.27)**

### What's new vs v23
Two untried feature engineering additions:

  1. geo_slot_std_hist : per-geohash × time_slot demand std from days 1-47
       - We have geo_std_hist (all-hours std) but not slot-level volatility
       - Highway geohashes have high variance at specific peak slots
       - Tells the model how reliable each geo×slot baseline is
       - ~31 rows/cell → stable std estimates
       - Fallback: GLOBAL_GEO_SLOT_STD for sparse cells

  2. geo_trend_hist : linear demand trend (slope) per geohash over 47 days
       - Is demand at this location growing or declining over time?
       - Computed as OLS slope of daily_mean vs day index (days 1-47)
       - Previously tried pre-hist features (LB 90.78) — now the model is
         much stronger so even a small trend signal may add value
       - Positive slope = demand increasing, negative = decreasing
       - Fallback: 0.0 (no trend) for geohashes with insufficient data

### Features carried from v23 (all unchanged)
  geo_mean (LOO), neighbor_geo_mean, geo_std (OOF), slot_mean (OOF), day_mean,
  geo_mean_hist, geo_mean_hist_tw, slot_mean_hist, neighbor_geo_mean_hist,
  geo_std_hist, dow_mean_hist, geo_dow_mean,
  geo_slot_mean_hist, dow_slot_mean_hist, geo_dow_slot_mean_hist,
  v23 Optuna params (num_leaves=456, feature_fraction=0.402)
"""

import pandas as pd
import numpy as np
import pygeohash as pgh
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
import lightgbm as lgb
from sklearn.metrics import r2_score, mean_squared_error

# ── Load historical data ──────────────────────────────────────────────────────
print("Loading training.csv (historical)...")
hist_raw = pd.read_csv("training.csv")
hist_raw["hour"]      = hist_raw["timestamp"].str.split(":").str[0].astype(int)
hist_raw["minute"]    = hist_raw["timestamp"].str.split(":").str[1].astype(int)
hist_raw["time_slot"] = hist_raw["hour"] * 4 + hist_raw["minute"] // 15

hist = hist_raw[hist_raw["day"] <= 47].copy()
hist["dow"] = (hist["day"] - 1) % 7

print(f"  Historical rows (days 1-47): {len(hist):,}  |  "
      f"unique geohashes: {hist['geohash6'].nunique()}")

# ── Historical lookup tables ──────────────────────────────────────────────────
# v18
geo_mean_hist = (hist.groupby("geohash6")["demand"]
                 .mean().rename("geo_mean_hist").reset_index()
                 .rename(columns={"geohash6": "geohash"}))

hist_tw = hist[hist["hour"].between(2, 13)]
geo_mean_hist_tw = (hist_tw.groupby("geohash6")["demand"]
                    .mean().rename("geo_mean_hist_tw").reset_index()
                    .rename(columns={"geohash6": "geohash"}))

slot_mean_hist = (hist.groupby("time_slot")["demand"]
                  .mean().rename("slot_mean_hist").reset_index())

# v19
geo_std_hist = (hist.groupby("geohash6")["demand"]
                .std().fillna(0).rename("geo_std_hist").reset_index()
                .rename(columns={"geohash6": "geohash"}))

dow_mean_hist = (hist.groupby("dow")["demand"]
                 .mean().rename("dow_mean_hist").reset_index())

geo_dow_mean = (hist.groupby(["geohash6", "dow"])["demand"]
                .mean().rename("geo_dow_mean").reset_index()
                .rename(columns={"geohash6": "geohash"}))

# v20
geo_slot_mean_hist = (hist.groupby(["geohash6", "time_slot"])["demand"]
                      .mean().rename("geo_slot_mean_hist").reset_index()
                      .rename(columns={"geohash6": "geohash"}))

dow_slot_mean_hist = (hist.groupby(["dow", "time_slot"])["demand"]
                      .mean().rename("dow_slot_mean_hist").reset_index())

# v21
print("  Computing geo_dow_slot_mean_hist (three-way interaction)...")
geo_dow_slot_mean_hist = (hist.groupby(["geohash6", "dow", "time_slot"])["demand"]
                          .mean().rename("geo_dow_slot_mean_hist").reset_index()
                          .rename(columns={"geohash6": "geohash"}))

# ── v24 NEW: geo_slot_std_hist ────────────────────────────────────────────────
# Per-geohash × time_slot demand std — slot-level volatility signal
print("  Computing geo_slot_std_hist...")
geo_slot_std_hist = (hist.groupby(["geohash6", "time_slot"])["demand"]
                     .std().fillna(0).rename("geo_slot_std_hist").reset_index()
                     .rename(columns={"geohash6": "geohash"}))

# ── v24 NEW: geo_trend_hist ───────────────────────────────────────────────────
# Linear demand trend (OLS slope) per geohash over days 1-47
# Uses per-geohash daily mean, then fits slope vs day index
print("  Computing geo_trend_hist (OLS slope per geohash)...")
geo_daily = (hist.groupby(["geohash6", "day"])["demand"]
             .mean().reset_index())

def compute_slope(group):
    x = group["day"].values.astype(float)
    y = group["demand"].values
    if len(x) < 2:
        return 0.0
    # OLS slope = cov(x,y) / var(x)
    x_c = x - x.mean()
    denom = (x_c ** 2).sum()
    if denom == 0:
        return 0.0
    return float((x_c * (y - y.mean())).sum() / denom)

geo_trend_hist = (geo_daily.groupby("geohash6")
                  .apply(compute_slope)
                  .rename("geo_trend_hist")
                  .reset_index()
                  .rename(columns={"geohash6": "geohash"}))

# Coverage and correlation stats
print(f"    geo_slot_std_hist rows  : {len(geo_slot_std_hist):,}")
print(f"    geo_trend_hist rows     : {len(geo_trend_hist):,}")
print(f"    geo_trend_hist range    : "
      f"{geo_trend_hist['geo_trend_hist'].min():.6f} – "
      f"{geo_trend_hist['geo_trend_hist'].max():.6f}")

# ── Global fallback values ────────────────────────────────────────────────────
GLOBAL_HIST_MEAN          = geo_mean_hist["geo_mean_hist"].mean()
GLOBAL_HIST_TW_MEAN       = geo_mean_hist_tw["geo_mean_hist_tw"].mean()
GLOBAL_SLOT_HIST          = slot_mean_hist["slot_mean_hist"].mean()
GLOBAL_STD_HIST           = geo_std_hist["geo_std_hist"].mean()
GLOBAL_DOW_MEAN           = dow_mean_hist["dow_mean_hist"].mean()
GLOBAL_GEO_DOW            = geo_dow_mean["geo_dow_mean"].mean()
GLOBAL_GEO_SLOT_HIST      = geo_slot_mean_hist["geo_slot_mean_hist"].mean()
GLOBAL_DOW_SLOT_HIST      = dow_slot_mean_hist["dow_slot_mean_hist"].mean()
GLOBAL_GEO_DOW_SLOT_HIST  = geo_dow_slot_mean_hist["geo_dow_slot_mean_hist"].mean()
GLOBAL_GEO_SLOT_STD       = geo_slot_std_hist["geo_slot_std_hist"].mean()
GLOBAL_GEO_TREND          = 0.0  # neutral fallback — no trend assumed

# ── Data loading ──────────────────────────────────────────────────────────────
train_raw = pd.read_csv("train.csv")
test_raw  = pd.read_csv("test.csv")

y_full = train_raw["demand"].copy()
train_raw.drop(columns=["demand"], inplace=True)

print(f"\nTrain: {train_raw.shape}, Test: {test_raw.shape}")
print(f"Demand stats: mean={y_full.mean():.4f}, std={y_full.std():.4f}, "
      f"skew={y_full.skew():.2f}")

# ── Cleaning ──────────────────────────────────────────────────────────────────
LANE_TO_ROAD = {4: "Highway", 5: "Highway"}

def clean(df, weather_medians=None, road_mode=None, fit=False):
    df = df.copy()
    if fit:
        df.dropna(subset=["Weather"], inplace=True)
        weather_medians = df.groupby("Weather")["Temperature"].median()
        df["Temperature"] = df.apply(
            lambda r: weather_medians[r["Weather"]] if pd.isna(r["Temperature"])
                      else r["Temperature"], axis=1)
        road_mode = df["RoadType"].mode()[0]
        df["RoadType"] = df.apply(
            lambda r: LANE_TO_ROAD.get(r["NumberofLanes"], road_mode)
                      if pd.isna(r["RoadType"]) else r["RoadType"], axis=1)
    else:
        weather_mode = weather_medians.index[0]
        df["Weather"] = df["Weather"].fillna(weather_mode)
        df["Temperature"] = df.apply(
            lambda r: weather_medians.get(r["Weather"], weather_medians.median())
                      if pd.isna(r["Temperature"]) else r["Temperature"], axis=1)
        df["RoadType"] = df.apply(
            lambda r: LANE_TO_ROAD.get(r["NumberofLanes"], road_mode)
                      if pd.isna(r["RoadType"]) else r["RoadType"], axis=1)
    return df, weather_medians, road_mode

train_raw, weather_medians, road_mode = clean(train_raw, fit=True)
y_full = y_full.loc[train_raw.index].reset_index(drop=True)
train_raw = train_raw.reset_index(drop=True)
test_raw, _, _ = clean(test_raw, weather_medians=weather_medians,
                        road_mode=road_mode, fit=False)
print(f"After cleaning — Train: {train_raw.shape}")

# ── Feature engineering ───────────────────────────────────────────────────────
def engineer(df):
    df = df.copy()
    df["lat"] = df["geohash"].apply(lambda x: pgh.decode(x)[0])
    df["lon"] = df["geohash"].apply(lambda x: pgh.decode(x)[1])
    df["hour"]      = df["timestamp"].str.split(":").str[0].astype(int)
    df["minute"]    = df["timestamp"].str.split(":").str[1].astype(int)
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15
    df["LargeVehicles"] = (df["LargeVehicles"] == "Allowed").astype(int)
    df["Landmarks"]     = (df["Landmarks"] == "Yes").astype(int)
    df["is_peak_morning"] = df["hour"].between(7, 10).astype(int)
    df["is_peak_evening"] = df["hour"].between(17, 21).astype(int)
    df["is_night"]        = (df["hour"].between(22, 23) |
                             df["hour"].between(0, 5)).astype(int)
    df["dow"] = (df["day"] - 1) % 7
    df.drop(columns=["minute", "timestamp"], inplace=True)
    return df

train_eng = engineer(train_raw)
test_eng  = engineer(test_raw)

# ── Attach all historical features ───────────────────────────────────────────
def attach_hist_features(df):
    df = df.copy()
    # v18-v21 (unchanged)
    df = df.merge(geo_mean_hist,          on="geohash",                       how="left")
    df = df.merge(geo_mean_hist_tw,       on="geohash",                       how="left")
    df = df.merge(slot_mean_hist,         on="time_slot",                     how="left")
    df = df.merge(geo_std_hist,           on="geohash",                       how="left")
    df = df.merge(dow_mean_hist,          on="dow",                           how="left")
    df = df.merge(geo_dow_mean,           on=["geohash", "dow"],              how="left")
    df = df.merge(geo_slot_mean_hist,     on=["geohash", "time_slot"],        how="left")
    df = df.merge(dow_slot_mean_hist,     on=["dow", "time_slot"],            how="left")
    df = df.merge(geo_dow_slot_mean_hist, on=["geohash", "dow", "time_slot"], how="left")
    # v24 new
    df = df.merge(geo_slot_std_hist,      on=["geohash", "time_slot"],        how="left")
    df = df.merge(geo_trend_hist,         on="geohash",                       how="left")

    df["geo_mean_hist"]          = df["geo_mean_hist"].fillna(GLOBAL_HIST_MEAN)
    df["geo_mean_hist_tw"]       = df["geo_mean_hist_tw"].fillna(GLOBAL_HIST_TW_MEAN)
    df["slot_mean_hist"]         = df["slot_mean_hist"].fillna(GLOBAL_SLOT_HIST)
    df["geo_std_hist"]           = df["geo_std_hist"].fillna(GLOBAL_STD_HIST)
    df["dow_mean_hist"]          = df["dow_mean_hist"].fillna(GLOBAL_DOW_MEAN)
    df["geo_dow_mean"]           = df["geo_dow_mean"].fillna(GLOBAL_GEO_DOW)
    df["geo_slot_mean_hist"]     = df["geo_slot_mean_hist"].fillna(GLOBAL_GEO_SLOT_HIST)
    df["dow_slot_mean_hist"]     = df["dow_slot_mean_hist"].fillna(GLOBAL_DOW_SLOT_HIST)
    mask = df["geo_dow_slot_mean_hist"].isna()
    df["geo_dow_slot_mean_hist"] = df["geo_dow_slot_mean_hist"].fillna(
        df["geo_slot_mean_hist"]).fillna(GLOBAL_GEO_DOW_SLOT_HIST)
    df["geo_slot_std_hist"]      = df["geo_slot_std_hist"].fillna(GLOBAL_GEO_SLOT_STD)
    df["geo_trend_hist"]         = df["geo_trend_hist"].fillna(GLOBAL_GEO_TREND)
    print(f"    geo_dow_slot sparse fallback: "
          f"{mask.sum():,} / {len(df):,} ({mask.mean()*100:.1f}%)")
    return df

train_eng = attach_hist_features(train_eng)
test_eng  = attach_hist_features(test_eng)
print(f"Features after engineering + hist: {train_eng.shape[1]} columns")

# ── Correlation check for new features ───────────────────────────────────────
print(f"\n  Correlation with train demand:")
for feat in ["geo_slot_std_hist", "geo_trend_hist"]:
    r = train_eng[feat].corr(y_full)
    print(f"    {feat:30s}: r = {r:.4f}")

# ── Label encoding ────────────────────────────────────────────────────────────
cat_cols = ["RoadType", "Weather"]
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train_eng[col], test_eng[col]], axis=0).astype(str)
    le.fit(combined)
    train_eng[col] = le.transform(train_eng[col].astype(str))
    test_eng[col]  = le.transform(test_eng[col].astype(str))
    encoders[col]  = le

test_ids = test_eng["Index"].copy()
train_eng.drop(columns=["Index"], inplace=True)
test_eng.drop(columns=["Index"],  inplace=True)

# ── Neighbor lookup ───────────────────────────────────────────────────────────
def get_8_neighbors(gh):
    try:
        top    = pgh.get_adjacent(gh, "top")
        bottom = pgh.get_adjacent(gh, "bottom")
        right  = pgh.get_adjacent(gh, "right")
        left   = pgh.get_adjacent(gh, "left")
        return [top, bottom, right, left,
                pgh.get_adjacent(top,    "right"), pgh.get_adjacent(top,    "left"),
                pgh.get_adjacent(bottom, "right"), pgh.get_adjacent(bottom, "left")]
    except Exception:
        return []

print("\nPre-computing neighbor lookup...")
all_geohashes = pd.concat([train_eng["geohash"], test_eng["geohash"]]).unique()
neighbor_map = {gh: get_8_neighbors(gh) for gh in all_geohashes}
print(f"  {len(neighbor_map):,} geohashes mapped.")

geo_mean_hist_dict = dict(zip(geo_mean_hist["geohash"], geo_mean_hist["geo_mean_hist"]))

def add_neighbor_geo_mean_hist(df):
    def row_nbr(gh):
        nbrs = neighbor_map.get(gh, [])
        vals = [geo_mean_hist_dict.get(n, GLOBAL_HIST_MEAN) for n in nbrs]
        return np.mean(vals) if vals else GLOBAL_HIST_MEAN
    df = df.copy()
    df["neighbor_geo_mean_hist"] = df["geohash"].map(row_nbr)
    return df

train_eng = add_neighbor_geo_mean_hist(train_eng)
test_eng  = add_neighbor_geo_mean_hist(test_eng)
print(f"Features after neighbor hist: {train_eng.shape[1]} columns")

# ── Optuna-tuned hyperparameters (v23, v21 feature set, 100 trials) ───────────
TUNED_PARAMS = {
    "objective":         "regression_l2",
    "metric":            "rmse",
    "verbosity":         -1,
    "n_jobs":            -1,
    "seed":              42,
    "learning_rate":     0.014449001675466647,
    "num_leaves":        456,
    "max_depth":         9,
    "min_child_samples": 5,
    "feature_fraction":  0.40152610747204887,
    "bagging_fraction":  0.7075066178801578,
    "bagging_freq":      5,
    "lambda_l1":         2.422539242596695e-05,
    "lambda_l2":         0.0002455258605380822,
}

# ── OOF aggregate stats ───────────────────────────────────────────────────────
def build_agg_stats(tr_geo, tr_slot, tr_day, y_tr_fold):
    geo_series = tr_geo.reset_index(drop=True)
    y_series   = y_tr_fold.reset_index(drop=True)
    geo_fold_df = pd.DataFrame({"geohash": geo_series, "demand": y_series})
    geo_agg = geo_fold_df.groupby("geohash")["demand"].agg(
        geo_mean_fold="mean", geo_std="std", geo_count="count").reset_index()
    geo_agg["geo_std"] = geo_agg["geo_std"].fillna(0)
    geo_sum   = geo_fold_df.groupby("geohash")["demand"].sum().rename("geo_sum")
    geo_count = geo_fold_df.groupby("geohash")["demand"].count().rename("geo_count")
    geo_fold_df = geo_fold_df.join(geo_sum, on="geohash").join(geo_count, on="geohash")
    global_mean = y_series.mean()
    geo_fold_df["geo_mean_loo"] = np.where(
        geo_fold_df["geo_count"] > 1,
        (geo_fold_df["geo_sum"] - geo_fold_df["demand"]) / (geo_fold_df["geo_count"] - 1),
        global_mean)
    slot_stats = (pd.concat([tr_slot.reset_index(drop=True), y_series], axis=1)
                  .set_axis(["time_slot", "demand"], axis=1)
                  .groupby("time_slot")["demand"].agg(slot_mean="mean").reset_index())
    day_stats = (pd.concat([tr_day.reset_index(drop=True), y_series], axis=1)
                 .set_axis(["day", "demand"], axis=1)
                 .groupby("day")["demand"].agg(day_mean="mean", day_std="std").reset_index())
    day_stats["day_std"] = day_stats["day_std"].fillna(0)
    globals_ = {"geo_mean":  global_mean,
                "slot_mean": slot_stats["slot_mean"].mean(),
                "day_mean":  day_stats["day_mean"].mean(),
                "day_std":   day_stats["day_std"].mean()}
    geo_stats_lookup = geo_agg[["geohash", "geo_mean_fold", "geo_std"]].rename(
        columns={"geo_mean_fold": "geo_mean"})
    return geo_fold_df, geo_stats_lookup, slot_stats, day_stats, globals_


def add_neighbor_geo_mean(df_slice, geo_mean_dict, global_mean):
    def row_nbr(gh):
        nbrs = neighbor_map.get(gh, [])
        vals = [geo_mean_dict.get(n, global_mean) for n in nbrs]
        return np.mean(vals) if vals else global_mean
    df_slice = df_slice.copy()
    df_slice["neighbor_geo_mean"] = df_slice["geohash"].map(row_nbr)
    return df_slice


def attach_agg_train(df_tr, geo_fold_df, geo_stats_lookup, slot_stats, day_stats, globals_):
    df_tr = df_tr.copy().reset_index(drop=True)
    geo_mean_dict = dict(zip(geo_stats_lookup["geohash"], geo_stats_lookup["geo_mean"]))
    df_tr = add_neighbor_geo_mean(df_tr, geo_mean_dict, globals_["geo_mean"])
    df_tr["geo_mean"] = geo_fold_df["geo_mean_loo"].values
    df_tr = df_tr.merge(geo_stats_lookup[["geohash", "geo_std"]], on="geohash", how="left")
    df_tr = df_tr.merge(slot_stats, on="time_slot", how="left")
    df_tr = df_tr.merge(day_stats,  on="day",       how="left")
    for col, fb in [("geo_mean", globals_["geo_mean"]), ("geo_std", 0),
                    ("slot_mean", globals_["slot_mean"]),
                    ("day_mean", globals_["day_mean"]), ("day_std", globals_["day_std"])]:
        df_tr[col] = df_tr[col].fillna(fb)
    df_tr.drop(columns=["geohash"], inplace=True)
    return df_tr


def attach_agg_val_test(df_slice, geo_stats_lookup, slot_stats, day_stats, globals_):
    df_slice = df_slice.copy()
    geo_mean_dict = dict(zip(geo_stats_lookup["geohash"], geo_stats_lookup["geo_mean"]))
    df_slice = add_neighbor_geo_mean(df_slice, geo_mean_dict, globals_["geo_mean"])
    df_slice = df_slice.merge(geo_stats_lookup, on="geohash",   how="left")
    df_slice = df_slice.merge(slot_stats,       on="time_slot", how="left")
    df_slice = df_slice.merge(day_stats,        on="day",       how="left")
    for col, fb in [("geo_mean", globals_["geo_mean"]), ("geo_std", 0),
                    ("slot_mean", globals_["slot_mean"]),
                    ("day_mean", globals_["day_mean"]), ("day_std", globals_["day_std"])]:
        df_slice[col] = df_slice[col].fillna(fb)
    df_slice.drop(columns=["geohash"], inplace=True)
    return df_slice

# ── 5-Fold KFold training ─────────────────────────────────────────────────────
N_SPLITS = 5
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_preds  = np.zeros(len(train_eng))
test_preds = np.zeros(len(test_eng))
fold_scores = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(train_eng)):
    print(f"Fold {fold+1}/{N_SPLITS}")
    y_tr_fold = y_full.iloc[tr_idx]
    geo_fold_df, geo_stats_lookup, slot_stats, day_stats, globals_ = build_agg_stats(
        train_eng["geohash"].iloc[tr_idx],
        train_eng["time_slot"].iloc[tr_idx],
        train_eng["day"].iloc[tr_idx],
        y_tr_fold)

    X_tr  = attach_agg_train(train_eng.iloc[tr_idx].copy(),
                              geo_fold_df, geo_stats_lookup, slot_stats, day_stats, globals_)
    X_val = attach_agg_val_test(train_eng.iloc[val_idx].copy(),
                                geo_stats_lookup, slot_stats, day_stats, globals_)
    X_te  = attach_agg_val_test(test_eng.copy(),
                                geo_stats_lookup, slot_stats, day_stats, globals_)

    y_tr  = y_full.iloc[tr_idx]
    y_val = y_full.iloc[val_idx]

    ds_tr  = lgb.Dataset(X_tr,  label=y_tr)
    ds_val = lgb.Dataset(X_val, label=y_val, reference=ds_tr)

    cb = [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
    model = lgb.train(TUNED_PARAMS, ds_tr, num_boost_round=8000,
                      valid_sets=[ds_tr, ds_val], valid_names=["train", "val"],
                      callbacks=cb)

    oof_preds[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
    fold_r2 = r2_score(y_val, oof_preds[val_idx])
    fold_scores.append(fold_r2)
    print(f"  Fold R2: {fold_r2:.6f}  |  LB est: {max(0, 100*fold_r2):.4f}")
    test_preds += model.predict(X_te, num_iteration=model.best_iteration) / N_SPLITS

    if fold == 0:
        importance = pd.Series(
            model.feature_importance(importance_type="gain"),
            index=X_tr.columns).sort_values(ascending=False)
        print(f"\n  Top 20 features by gain (fold 1):")
        print(importance.head(20).to_string())
        print()

# ── Final metrics ─────────────────────────────────────────────────────────────
oof_r2   = r2_score(y_full, oof_preds)
oof_rmse = np.sqrt(mean_squared_error(y_full, oof_preds))
V23_OOF_R2 = 0.959192  # update with actual v23 OOF after run

print()
print("=" * 60)
print(f"OOF RMSE        : {oof_rmse:.6f}")
print(f"OOF R2          : {oof_r2:.6f}  (v23 ref: {V23_OOF_R2:.6f})")
print(f"OOF R2 delta    : {oof_r2 - V23_OOF_R2:+.6f}")
print(f"LB Score (est.) : {max(0, 100*oof_r2):.4f}")
print(f"Per-fold R2     : {[round(s, 4) for s in fold_scores]}")
print("=" * 60)

# ── Save submission ───────────────────────────────────────────────────────────
test_preds = np.clip(test_preds, 0, None)
submission = pd.DataFrame({"Index": test_ids.values, "demand": test_preds})
submission.to_csv("submission_v24.csv", index=False)
print("\nSaved submission_v24.csv")
print(submission.head(10))
