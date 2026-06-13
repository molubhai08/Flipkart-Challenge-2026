# extract_lookups.py
# Run this ONCE to generate lookup_tables.json from training.csv
# After that, submission_final.py runs without training.csv

import pandas as pd
import numpy as np
import json

print("Loading training.csv...")
hist_raw = pd.read_csv("training.csv")
hist_raw["hour"]      = hist_raw["timestamp"].str.split(":").str[0].astype(int)
hist_raw["minute"]    = hist_raw["timestamp"].str.split(":").str[1].astype(int)
hist_raw["time_slot"] = hist_raw["hour"] * 4 + hist_raw["minute"] // 15

hist = hist_raw[hist_raw["day"] <= 47].copy()
hist["dow"] = (hist["day"] - 1) % 7
print(f"  Rows (days 1-47): {len(hist):,}")

# ── Per-geohash lookups ───────────────────────────────────────────────────────
print("Computing per-geohash lookups...")
geo_mean_hist    = hist.groupby("geohash6")["demand"].mean().round(8).to_dict()
geo_mean_hist_tw = (hist[hist["hour"].between(2, 13)]
                    .groupby("geohash6")["demand"].mean().round(8).to_dict())
geo_std_hist     = hist.groupby("geohash6")["demand"].std().fillna(0).round(8).to_dict()

# geo_trend_hist: OLS slope per geohash over days 1-47
geo_daily = hist.groupby(["geohash6", "day"])["demand"].mean().reset_index()
def compute_slope(group):
    x = group["day"].values.astype(float)
    y = group["demand"].values
    if len(x) < 2: return 0.0
    x_c = x - x.mean()
    denom = (x_c ** 2).sum()
    if denom == 0: return 0.0
    return float((x_c * (y - y.mean())).sum() / denom)
geo_trend_hist = (geo_daily.groupby("geohash6")
                  .apply(compute_slope)
                  .round(10).to_dict())

# ── DOW lookups ───────────────────────────────────────────────────────────────
print("Computing DOW lookups...")
dow_mean_hist = hist.groupby("dow")["demand"].mean().round(8).to_dict()
# geo_dow_mean: key = "geohash_dow"
geo_dow_mean_raw = hist.groupby(["geohash6", "dow"])["demand"].mean().round(8)
geo_dow_mean = {f"{k[0]}_{k[1]}": float(v) for k, v in geo_dow_mean_raw.items()}

# ── Slot lookups ──────────────────────────────────────────────────────────────
print("Computing slot lookups...")
slot_mean_hist = hist.groupby("time_slot")["demand"].mean().round(8).to_dict()
# Convert int keys to str for JSON
slot_mean_hist = {int(k): float(v) for k, v in slot_mean_hist.items()}
dow_mean_hist  = {int(k): float(v) for k, v in dow_mean_hist.items()}

# geo_slot_mean_hist: key = "geohash_slot"
geo_slot_mean_raw = hist.groupby(["geohash6", "time_slot"])["demand"].mean().round(8)
geo_slot_mean_hist = {f"{k[0]}_{k[1]}": float(v) for k, v in geo_slot_mean_raw.items()}

# geo_slot_std_hist: key = "geohash_slot"
geo_slot_std_raw = hist.groupby(["geohash6", "time_slot"])["demand"].std().fillna(0).round(8)
geo_slot_std_hist = {f"{k[0]}_{k[1]}": float(v) for k, v in geo_slot_std_raw.items()}

# dow_slot_mean_hist: key = "dow_slot"
dow_slot_mean_raw = hist.groupby(["dow", "time_slot"])["demand"].mean().round(8)
dow_slot_mean_hist = {f"{k[0]}_{k[1]}": float(v) for k, v in dow_slot_mean_raw.items()}

# geo_dow_slot_mean_hist: key = "geohash_dow_slot"
print("Computing geo_dow_slot_mean_hist (largest table, ~1min)...")
geo_dow_slot_raw = hist.groupby(["geohash6", "dow", "time_slot"])["demand"].mean().round(8)
geo_dow_slot_mean_hist = {f"{k[0]}_{k[1]}_{k[2]}": float(v)
                          for k, v in geo_dow_slot_raw.items()}

# ── Global fallbacks ──────────────────────────────────────────────────────────
globals_dict = {
    "GLOBAL_HIST_MEAN":         float(np.mean(list(geo_mean_hist.values()))),
    "GLOBAL_HIST_TW_MEAN":      float(np.mean(list(geo_mean_hist_tw.values()))),
    "GLOBAL_SLOT_HIST":         float(np.mean(list(slot_mean_hist.values()))),
    "GLOBAL_STD_HIST":          float(np.mean(list(geo_std_hist.values()))),
    "GLOBAL_DOW_MEAN":          float(np.mean(list(dow_mean_hist.values()))),
    "GLOBAL_GEO_DOW":           float(np.mean(list(geo_dow_mean.values()))),
    "GLOBAL_GEO_SLOT_HIST":     float(np.mean(list(geo_slot_mean_hist.values()))),
    "GLOBAL_DOW_SLOT_HIST":     float(np.mean(list(dow_slot_mean_hist.values()))),
    "GLOBAL_GEO_DOW_SLOT_HIST": float(np.mean(list(geo_dow_slot_mean_hist.values()))),
    "GLOBAL_GEO_SLOT_STD":      float(np.mean(list(geo_slot_std_hist.values()))),
    "GLOBAL_GEO_TREND":         0.0,
}

# ── Save ──────────────────────────────────────────────────────────────────────
print("Saving lookup_tables.json...")
output = {
    "globals":               globals_dict,
    "geo_mean_hist":         geo_mean_hist,
    "geo_mean_hist_tw":      geo_mean_hist_tw,
    "geo_std_hist":          geo_std_hist,
    "geo_trend_hist":        geo_trend_hist,
    "dow_mean_hist":         dow_mean_hist,
    "slot_mean_hist":        slot_mean_hist,
    "geo_dow_mean":          geo_dow_mean,
    "geo_slot_mean_hist":    geo_slot_mean_hist,
    "geo_slot_std_hist":     geo_slot_std_hist,
    "dow_slot_mean_hist":    dow_slot_mean_hist,
    "geo_dow_slot_mean_hist":geo_dow_slot_mean_hist,
}

with open("lookup_tables.json", "w") as f:
    json.dump(output, f, separators=(",", ":"))

import os
size_mb = os.path.getsize("lookup_tables.json") / 1024 / 1024
print(f"Saved lookup_tables.json  ({size_mb:.1f} MB)")
print(f"  Entries: geo_mean_hist={len(geo_mean_hist)}, "
      f"geo_slot={len(geo_slot_mean_hist)}, "
      f"geo_dow_slot={len(geo_dow_slot_mean_hist)}")
print("Done. Now run submission_final.py")
