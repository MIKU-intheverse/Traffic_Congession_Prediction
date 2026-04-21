#!/usr/bin/env python3
"""
preprocess.py — Align and validate all 9 CSV datasets for the MPI pipeline.

Usage:
    python3 scripts/preprocess.py <raw_data_dir> <output_data_dir>

What it does:
  1. Reads all source CSVs
  2. Aligns record counts to the smallest dataset (sensor CSV drives the index)
  3. Sorts all files by timestamp so row-order matching in C works correctly
  4. Writes cleaned copies to <output_data_dir>/
  5. Prints a dataset summary
"""

import os, sys
import pandas as pd
import numpy as np

RAW  = sys.argv[1] if len(sys.argv) > 1 else "raw_data"
OUT  = sys.argv[2] if len(sys.argv) > 2 else "data"
os.makedirs(OUT, exist_ok=True)

# ── File map ──────────────────────────────────────────────────────────────
FILES = {
    "01": "01_sensor_traffic_air_quality.csv",
    "02": "02_cctv_video_metadata.csv",
    "03": "03_text_incident_reports.csv",
    "04": "04_gps_probe_vehicle.csv",
    "05": "05_weather_station.csv",
    "06e":"06_graph_edges_roads.csv",
    "06n":"06_graph_nodes_intersections.csv",
    "07": "07_events_emergency.csv",
    "08": "08_missing_modality_log.csv",
}

dfs = {}
for key, fname in FILES.items():
    path = os.path.join(RAW, fname)
    if not os.path.exists(path):
        print(f"  [WARN] Missing: {path}")
        continue
    df = pd.read_csv(path, low_memory=False)
    dfs[key] = df
    print(f"  Loaded {fname}: {len(df)} rows × {len(df.columns)} cols")

# ── Sort time-series files by timestamp ───────────────────────────────────
for key in ["01","02","03","04","05","08"]:
    if key in dfs and "timestamp" in dfs[key].columns:
        dfs[key]["timestamp"] = pd.to_datetime(dfs[key]["timestamp"], errors="coerce")
        dfs[key] = dfs[key].sort_values("timestamp").reset_index(drop=True)

# ── Align row counts to sensor CSV (file 01 is the master) ───────────────
N = len(dfs["01"]) if "01" in dfs else 0
print(f"\n  Master record count (sensor CSV): {N}")

for key in ["02","03","04","05","08"]:
    if key not in dfs:
        continue
    df = dfs[key]
    if len(df) < N:
        # Repeat / cycle rows to pad
        repeats = (N // len(df)) + 1
        dfs[key] = pd.concat([df]*repeats, ignore_index=True).iloc[:N]
    elif len(df) > N:
        dfs[key] = df.iloc[:N].reset_index(drop=True)
    print(f"  Aligned [{key}] → {len(dfs[key])} rows")

# ── Basic imputation on numeric columns ──────────────────────────────────
def impute_df(df):
    for col in df.select_dtypes(include=[np.number]).columns:
        median = df[col].median()
        df[col] = df[col].fillna(median)
    return df

for key in dfs:
    dfs[key] = impute_df(dfs[key])

# ── Write cleaned CSVs ────────────────────────────────────────────────────
for key, fname in FILES.items():
    if key in dfs:
        out_path = os.path.join(OUT, fname)
        dfs[key].to_csv(out_path, index=False)
        print(f"  Written: {out_path}")

# ── Class balance report ──────────────────────────────────────────────────
if "01" in dfs and "congestion_level" in dfs["01"].columns:
    print("\n  Congestion label distribution:")
    print(dfs["01"]["congestion_level"].value_counts().to_string())

print("\n[OK] Preprocessing complete.")
