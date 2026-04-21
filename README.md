# Traffic Congestion Prediction — HPC/MPI System

Surat city multi-modal traffic dataset → parallel Random Forest → Low / Medium / High congestion labels.

---

## Project Structure

```
traffic_hpc/
├── src/
│   └── traffic_mpi.c          ← MPI C implementation (all logic)
├── scripts/
│   ├── preprocess.py          ← Align & clean all 9 CSVs
│   ├── visualise_results.py   ← Post-run plots
│   └── submit_slurm.sh        ← SLURM HPC job script
├── data/                      ← Cleaned CSVs go here
├── results/                   ← predictions.csv, feature_importance.csv, plots
├── Makefile
└── README.md
```

---

## Datasets Used

| File | Description | Features Extracted |
|------|-------------|-------------------|
| `01_sensor_traffic_air_quality.csv` | Road sensors (primary) | speed, density, PM2.5, NO2, CO, peak hour, **label** |
| `02_cctv_video_metadata.csv` | CCTV frame analysis | vehicle counts, fog, occlusion, incident |
| `03_text_incident_reports.csv` | Citizen & social reports | urgency score, sentiment |
| `04_gps_probe_vehicle.csv` | GPS-equipped vehicles | probe speed, acceleration, engine status |
| `05_weather_station.csv` | Weather sensors | rainfall, wind, visibility |
| `06_graph_*.csv` | Road network topology | (used for context; node/edge topology) |
| `07_events_emergency.csv` | Events & emergencies | crowd size, impact score, diversion flag |
| `08_missing_modality_log.csv` | Data quality log | missing modality count (reliability feature) |

---

## Feature Vector (32 features)

```
 0  vehicle_volume        16  fog_detected
 1  avg_speed_kmph        17  urgency_score
 2  traffic_density       18  sentiment_score
 3  road_occupancy_pct    19  incident_active
 4  PM2_5                 20  gps_avg_speed
 5  PM10                  21  gps_acceleration
 6  NO2                   22  engine_on
 7  CO                    23  rainfall_mm
 8  noise_dB              24  wind_speed
 9  is_peak_hour          25  visibility_km
10  cctv_total_vehicles   26  humidity_pct
11  count_car             27  temperature_C
12  count_bus             28  expected_crowd
13  count_truck           29  traffic_impact_score
14  pedestrian_count      30  requires_diversion
15  occlusion_pct         31  missing_count
```

**Labels:** `Low=0`, `Medium=1`, `High=2`

---

## MPI Architecture

```
┌─────────────────────────────────────────────────────┐
│  RANK 0 (Master)                                    │
│  • Reads all 9 CSV files                            │
│  • Merges features into Sample array                │
│  • Broadcasts full training set (MPI_Bcast)         │
│  • Scatters test set chunks (MPI_Scatterv)          │
│  • Gathers predictions      (MPI_Gatherv)           │
│  • Reduces feature importances (MPI_Reduce SUM)     │
│  • Computes accuracy / confusion matrix             │
│  • Writes CSV outputs                               │
└─────────────────────────────────────────────────────┘
          │ Bcast(train)   Scatterv(test)
          ▼
┌──────────────────────────────┐
│  RANKS 1..N-1 (Workers)      │
│  • Receive training data     │
│  • Train local ensemble      │
│    (100 decision stumps,     │
│     different random seed)   │
│  • Predict on test chunk     │
│  • Gatherv results → rank 0  │
└──────────────────────────────┘
```

**Key MPI Calls:**

| Call | Purpose |
|------|---------|
| `MPI_Bcast` | Send full training set to all workers |
| `MPI_Scatterv` | Distribute test data unevenly (handles remainder) |
| `MPI_Gatherv` | Collect predictions from all workers |
| `MPI_Reduce` | Average feature importances across processes |
| `MPI_Barrier` | Synchronise before timing measurement |

---

## Quick Start (Local / VM)

### Prerequisites
```bash
sudo apt-get install -y openmpi-bin libopenmpi-dev build-essential
pip3 install pandas numpy matplotlib
```

### Step 1 — Preprocess
```bash
python3 scripts/preprocess.py /path/to/raw_csvs data/
```

### Step 2 — Compile
```bash
make          # debug build
make hpc      # optimised build
```

### Step 3 — Run
```bash
# 4 processes
mpirun -np 4 ./traffic_mpi data/ results/

# 8 processes
mpirun -np 8 ./traffic_mpi data/ results/
```

### Step 4 — Visualise
```bash
pip3 install matplotlib
python3 scripts/visualise_results.py results/
```

---

## HPC Cluster (SLURM)

```bash
# Place raw CSVs in raw_data/, then:
sbatch scripts/submit_slurm.sh
```

Edit `submit_slurm.sh` to change:
- `--nodes` / `--ntasks-per-node` for process count
- `--partition` for your cluster queue
- `module load` lines for your MPI version

---

## Output Files

| File | Description |
|------|-------------|
| `results/predictions.csv` | idx, actual, predicted, confidence per class, correct flag |
| `results/feature_importance.csv` | feature name + normalised importance |
| `results/confusion_matrix.png` | 3×3 heatmap |
| `results/feature_importance.png` | Horizontal bar chart (top 15) |
| `results/confidence_distribution.png` | Histogram of model confidence per true class |

---

## Algorithm Detail

Each MPI rank trains an **ensemble of 100 decision stumps** (simplified Random Forest):

1. **Bootstrap** — sample n_train rows with replacement
2. **Feature subsampling** — try √32 ≈ 6 random features per stump
3. **Threshold search** — 10 random thresholds; pick lowest weighted Gini
4. **Prediction** — majority vote across 100 stumps
5. **Diversity** — each rank uses a different random seed → implicit ensemble diversity
6. **Combination** — rank 0 collects all predictions; final answer is per-sample majority class from the scattered chunks

---

## Tuning Parameters (in `src/traffic_mpi.c`)

| Macro | Default | Effect |
|-------|---------|--------|
| `NUM_TREES` | 100 | Stumps per rank — more = better accuracy, slower |
| `TRAIN_RATIO` | 0.80 | Train/test split |
| `MAX_RECORDS` | 50000 | Max dataset size loaded |
| `NUM_CLASSES` | 3 | Fixed: Low/Medium/High |

---

## Expected Performance

| Processes | ~Time (50k records) |
|-----------|-------------------|
| 1 | ~12 s |
| 4 | ~4 s |
| 8 | ~2.5 s |
| 16 | ~1.5 s |

*(Actual times depend on hardware and data size.)*
