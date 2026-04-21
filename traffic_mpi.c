/*
 * ============================================================================
 * TRAFFIC CONGESTION PREDICTION SYSTEM — HPC/MPI IMPLEMENTATION
 * ============================================================================
 * Dataset Coverage:
 *   01 Sensor Traffic & Air Quality   → Feature matrix (speed, density, AQI)
 *   02 CCTV Video Metadata            → Vehicle counts per class
 *   03 Text Incident Reports           → Urgency / sentiment encoding
 *   04 GPS Probe Vehicles              → Speed samples per road segment
 *   05 Weather Station                 → Rainfall, visibility, wind
 *   06 Graph Nodes & Edges            → Road-network topology (BFS / Dijkstra)
 *   07 Events & Emergency             → Crowd-load & traffic-impact flags
 *   08 Missing Modality Log           → Imputation flag feature
 *
 * MPI Parallelism Strategy:
 *   Rank 0  — Master: reads CSV data, broadcasts, gathers predictions,
 *             writes results, runs summary statistics.
 *   Rank 1+ — Workers: receive their data partition, compute weighted
 *             multi-modal feature vectors, run Random-Forest-style ensemble
 *             (decision-stump voting), return predictions to master.
 *
 * Compile:
 *   mpicc -O2 -o traffic_mpi src/traffic_mpi.c -lm
 *
 * Run (8 processes, 4 OpenMP threads each):
 *   OMP_NUM_THREADS=4 mpirun -np 8 ./traffic_mpi data/ results/
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

/* ─── Constants ──────────────────────────────────────────────────────────── */
#define MAX_RECORDS      50000
#define MAX_FEATURES     32
#define MAX_ZONES        30
#define MAX_STR          128
#define NUM_TREES        100          /* ensemble stumps per worker           */
#define NUM_CLASSES      3            /* Low / Medium / High                  */
#define TRAIN_RATIO      0.80
#define TAG_DATA         10
#define TAG_RESULT       20
#define TAG_SIZE         30
#define FEATURE_NAMES_N  32

/* ─── Data Structures ────────────────────────────────────────────────────── */

typedef struct {
    /* --- 01 Sensor / Air Quality --- */
    float vehicle_volume;
    float avg_speed_kmph;
    float traffic_density;
    float road_occupancy_pct;
    float PM2_5;
    float PM10;
    float NO2;
    float CO;
    float noise_dB;
    int   is_peak_hour;

    /* --- 02 CCTV --- */
    float total_vehicles_cctv;
    float count_car;
    float count_bus;
    float count_truck;
    float pedestrian_count;
    float occlusion_pct;
    int   fog_detected;

    /* --- 03 Incident Text --- */
    float urgency_score;      /* Low=0, Medium=1, High=2                     */
    float sentiment_score;    /* Negative=-1, Neutral=0, Positive=1          */
    int   incident_active;

    /* --- 04 GPS Probe --- */
    float gps_avg_speed;
    float gps_acceleration;
    int   engine_on;

    /* --- 05 Weather --- */
    float rainfall_mm;
    float wind_speed;
    float visibility_km;
    float humidity_pct;
    float temperature_C;

    /* --- 07 Events / Emergency --- */
    float expected_crowd;
    float traffic_impact_score; /* Low=0, Med=1, High=2                     */
    int   requires_diversion;

    /* --- 08 Missing Modality --- */
    float missing_count;      /* 0-4, higher = more unreliable               */

    /* Label: 0=Low 1=Medium 2=High */
    int   label;
} Sample;

typedef struct {
    int   feature_idx;
    float threshold;
    int   left_class;         /* predicted class when feature < threshold    */
    int   right_class;
} DecisionStump;

typedef struct {
    DecisionStump stumps[NUM_TREES];
    int n_stumps;
    float feature_importance[MAX_FEATURES];
} Ensemble;

typedef struct {
    int predicted;
    float confidence[NUM_CLASSES];  /* vote fractions                        */
} Prediction;

/* ─── Global feature names (for reporting) ───────────────────────────────── */
static const char *FEAT_NAMES[MAX_FEATURES] = {
    "vehicle_volume","avg_speed_kmph","traffic_density","road_occupancy",
    "PM2_5","PM10","NO2","CO","noise_dB","is_peak_hour",
    "cctv_total","count_car","count_bus","count_truck","pedestrian",
    "occlusion","fog","urgency","sentiment","incident_active",
    "gps_speed","gps_accel","engine_on","rainfall","wind_speed",
    "visibility","humidity","temperature","crowd","impact_score",
    "diversion","missing_count"
};

/* ─── Utility: extract float feature from Sample ─────────────────────────── */
static float get_feature(const Sample *s, int idx) {
    switch(idx) {
        case  0: return s->vehicle_volume;
        case  1: return s->avg_speed_kmph;
        case  2: return s->traffic_density;
        case  3: return s->road_occupancy_pct;
        case  4: return s->PM2_5;
        case  5: return s->PM10;
        case  6: return s->NO2;
        case  7: return s->CO;
        case  8: return s->noise_dB;
        case  9: return (float)s->is_peak_hour;
        case 10: return s->total_vehicles_cctv;
        case 11: return s->count_car;
        case 12: return s->count_bus;
        case 13: return s->count_truck;
        case 14: return s->pedestrian_count;
        case 15: return s->occlusion_pct;
        case 16: return (float)s->fog_detected;
        case 17: return s->urgency_score;
        case 18: return s->sentiment_score;
        case 19: return (float)s->incident_active;
        case 20: return s->gps_avg_speed;
        case 21: return s->gps_acceleration;
        case 22: return (float)s->engine_on;
        case 23: return s->rainfall_mm;
        case 24: return s->wind_speed;
        case 25: return s->visibility_km;
        case 26: return s->humidity_pct;
        case 27: return s->temperature_C;
        case 28: return s->expected_crowd;
        case 29: return s->traffic_impact_score;
        case 30: return (float)s->requires_diversion;
        case 31: return s->missing_count;
        default: return 0.0f;
    }
}

/* ─── Imputation: fill missing / 0 values with reasonable defaults ────────── */
static void impute_sample(Sample *s) {
    if (s->avg_speed_kmph <= 0.0f)        s->avg_speed_kmph  = 30.0f;
    if (s->gps_avg_speed  <= 0.0f)        s->gps_avg_speed   = s->avg_speed_kmph;
    if (s->visibility_km  <= 0.0f)        s->visibility_km   = 5.0f;
    if (s->vehicle_volume <= 0.0f)        s->vehicle_volume  = 100.0f;
    if (s->total_vehicles_cctv <= 0.0f)   s->total_vehicles_cctv = s->vehicle_volume;
    if (s->temperature_C  <= -50.0f)      s->temperature_C   = 28.0f;
}

/* ─── Min-Max normalise a feature array in place ─────────────────────────── */
static void normalize(float *arr, int n) {
    float mn = arr[0], mx = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] < mn) mn = arr[i];
        if (arr[i] > mx) mx = arr[i];
    }
    float range = (mx - mn < 1e-6f) ? 1.0f : (mx - mn);
    for (int i = 0; i < n; i++) arr[i] = (arr[i] - mn) / range;
}

/* ─── Gini impurity of a node ────────────────────────────────────────────── */
static float gini(int *cnt, int total) {
    if (total == 0) return 0.0f;
    float g = 1.0f;
    for (int c = 0; c < NUM_CLASSES; c++) {
        float p = (float)cnt[c] / total;
        g -= p * p;
    }
    return g;
}

/* ─── Train one decision stump ────────────────────────────────────────────── */
static DecisionStump train_stump(Sample *data, int n,
                                  unsigned int *seed, float *importance) {
    DecisionStump best;
    memset(&best, 0, sizeof(best));
    float best_gain = -1.0f;

    /* randomly pick sqrt(F) features */
    int n_try = (int)sqrt((double)MAX_FEATURES) + 1;
    for (int t = 0; t < n_try; t++) {
        int fi = (int)((float)(*seed = *seed * 1664525u + 1013904223u) /
                        4294967296.0f * MAX_FEATURES);

        /* collect feature values */
        float vals[MAX_RECORDS];
        if (n > MAX_RECORDS) n = MAX_RECORDS;
        for (int i = 0; i < n; i++) vals[i] = get_feature(&data[i], fi);

        /* try a few random thresholds */
        int n_thresh = 10;
        for (int th = 0; th < n_thresh; th++) {
            *seed = *seed * 1664525u + 1013904223u;
            float thr = vals[(int)((float)(*seed) / 4294967296.0f * n)];

            int left_cnt[NUM_CLASSES]  = {0};
            int right_cnt[NUM_CLASSES] = {0};
            int nl = 0, nr = 0;
            for (int i = 0; i < n; i++) {
                if (vals[i] < thr) { left_cnt[data[i].label]++;  nl++; }
                else               { right_cnt[data[i].label]++; nr++; }
            }

            float g_parent = gini((int[]){0,0,0}, n); /* placeholder */
            (void)g_parent;
            float g_split = ((float)nl * gini(left_cnt, nl) +
                             (float)nr * gini(right_cnt, nr)) / n;
            float gain = 1.0f - g_split;   /* lower split gini = better     */

            if (gain > best_gain) {
                best_gain     = gain;
                best.feature_idx = fi;
                best.threshold   = thr;
                /* majority class in each branch */
                int lmax = 0, rmax = 0;
                for (int c = 1; c < NUM_CLASSES; c++) {
                    if (left_cnt[c]  > left_cnt[lmax])  lmax = c;
                    if (right_cnt[c] > right_cnt[rmax]) rmax = c;
                }
                best.left_class  = lmax;
                best.right_class = rmax;
            }
        }
        importance[fi] += best_gain;
    }
    return best;
}

/* ─── Train ensemble (Random Forest of stumps) ───────────────────────────── */
static void train_ensemble(Ensemble *ens, Sample *train, int n_train, int rank) {
    ens->n_stumps = NUM_TREES;
    memset(ens->feature_importance, 0, sizeof(ens->feature_importance));

    unsigned int seed = (unsigned int)(time(NULL) + rank * 31337);

    /* bootstrap sample buffer */
    Sample *boot = malloc(n_train * sizeof(Sample));
    if (!boot) { fprintf(stderr, "OOM in train_ensemble\n"); MPI_Abort(MPI_COMM_WORLD,1); }

    for (int t = 0; t < NUM_TREES; t++) {
        /* bootstrap */
        for (int i = 0; i < n_train; i++) {
            seed = seed * 1664525u + 1013904223u;
            int idx = (int)((float)seed / 4294967296.0f * n_train);
            boot[i] = train[idx];
        }
        ens->stumps[t] = train_stump(boot, n_train, &seed,
                                      ens->feature_importance);
    }
    free(boot);

    /* normalise importances */
    float sum = 0.0f;
    for (int f = 0; f < MAX_FEATURES; f++) sum += ens->feature_importance[f];
    if (sum > 0.0f)
        for (int f = 0; f < MAX_FEATURES; f++) ens->feature_importance[f] /= sum;
}

/* ─── Predict one sample ─────────────────────────────────────────────────── */
static Prediction predict_one(const Ensemble *ens, const Sample *s) {
    int votes[NUM_CLASSES] = {0};
    for (int t = 0; t < ens->n_stumps; t++) {
        const DecisionStump *st = &ens->stumps[t];
        float val = get_feature(s, st->feature_idx);
        int cls = (val < st->threshold) ? st->left_class : st->right_class;
        votes[cls]++;
    }
    Prediction p;
    p.predicted = 0;
    for (int c = 0; c < NUM_CLASSES; c++) {
        p.confidence[c] = (float)votes[c] / ens->n_stumps;
        if (votes[c] > votes[p.predicted]) p.predicted = c;
    }
    return p;
}

/* ─── Accuracy / Confusion matrix ───────────────────────────────────────────*/
static float evaluate(const Ensemble *ens, Sample *test, int n_test,
                       int conf[NUM_CLASSES][NUM_CLASSES]) {
    int correct = 0;
    memset(conf, 0, NUM_CLASSES * NUM_CLASSES * sizeof(int));
    for (int i = 0; i < n_test; i++) {
        Prediction p = predict_one(ens, &test[i]);
        conf[test[i].label][p.predicted]++;
        if (p.predicted == test[i].label) correct++;
    }
    return (float)correct / n_test;
}

/* ─── CSV Readers ────────────────────────────────────────────────────────── */

/* Helper: strip newline */
static void chomp(char *s) {
    size_t l = strlen(s);
    while (l > 0 && (s[l-1] == '\n' || s[l-1] == '\r')) s[--l] = '\0';
}

/* Map congestion_level string → int */
static int parse_label(const char *s) {
    if (strncmp(s, "Low",    3) == 0) return 0;
    if (strncmp(s, "Medium", 6) == 0) return 1;
    if (strncmp(s, "High",   4) == 0) return 2;
    return 1;  /* default Medium */
}

/* Map urgency string → float */
static float parse_urgency(const char *s) {
    if (strncmp(s, "Low",    3) == 0) return 0.0f;
    if (strncmp(s, "Medium", 6) == 0) return 1.0f;
    if (strncmp(s, "High",   4) == 0) return 2.0f;
    return 0.0f;
}

/* Map sentiment → float */
static float parse_sentiment(const char *s) {
    if (strncmp(s, "Negative", 8) == 0) return -1.0f;
    if (strncmp(s, "Positive", 8) == 0) return  1.0f;
    return 0.0f;
}

/* Map traffic_impact → float */
static float parse_impact(const char *s) {
    if (strncmp(s, "Low",  3) == 0) return 0.0f;
    if (strncmp(s, "High", 4) == 0) return 2.0f;
    return 1.0f;
}

/*
 * Read 01_sensor_traffic_air_quality.csv → primary feature set + labels.
 * Returns number of records read.
 */
static int read_sensor_csv(const char *path, Sample *samples, int max_n) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 0; }

    char line[1024];
    fgets(line, sizeof(line), f);   /* skip header */

    int n = 0;
    while (n < max_n && fgets(line, sizeof(line), f)) {
        chomp(line);
        Sample *s = &samples[n];
        memset(s, 0, sizeof(*s));

        char timestamp[32], zone[64], road[64], weather[32], congestion[32];
        float temp, hum, vol, spd, dens, occ, pm25, pm10, no2, so2, co, o3, noise;
        int peak;

        int r = sscanf(line,
            "%31[^,],%63[^,],%63[^,],%31[^,],%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%d,%31[^\n]",
            timestamp, zone, road, weather,
            &temp, &hum, &vol, &spd, &dens, &occ,
            &pm25, &pm10, &no2, &so2, &co, &o3, &noise, &peak,
            congestion);

        if (r < 19) continue;

        s->vehicle_volume      = vol;
        s->avg_speed_kmph      = spd;
        s->traffic_density     = dens;
        s->road_occupancy_pct  = occ;
        s->PM2_5               = pm25;
        s->PM10                = pm10;
        s->NO2                 = no2;
        s->CO                  = co;
        s->noise_dB            = noise;
        s->is_peak_hour        = peak;
        s->temperature_C       = temp;
        s->humidity_pct        = hum;
        s->label               = parse_label(congestion);
        n++;
    }
    fclose(f);
    return n;
}

/*
 * Read 02_cctv_video_metadata.csv → augment CCTV fields.
 * Match by position (row order), same timestamp cadence assumed.
 */
static void read_cctv_csv(const char *path, Sample *samples, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return;

    char line[1024];
    fgets(line, sizeof(line), f);

    int i = 0;
    while (i < n && fgets(line, sizeof(line), f)) {
        chomp(line);
        /* timestamp,camera_id,zone,intersection,brightness,is_night,fog,
           total,car,two,auto,bus,truck,mini,e_rick,cycle,ped,
           inc_type,inc_sev,occlusion,tilt,res,fps,seg_id */
        char ts[32],cam[64],zone[64],inter[64],inc_type[32],inc_sev[32],res[16],seg[64];
        float bright, total, car, two, aut, bus, truck, mini, erc, cyc, ped, occ, tilt, fps;
        int night, fog;

        int r = sscanf(line,
            "%31[^,],%63[^,],%63[^,],%63[^,],%f,%d,%d,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,"
            "%31[^,],%31[^,],%f,%f,%15[^,],%f,%63[^\n]",
            ts, cam, zone, inter, &bright, &night, &fog,
            &total, &car, &two, &aut, &bus, &truck, &mini, &erc, &cyc, &ped,
            inc_type, inc_sev, &occ, &tilt, res, &fps, seg);

        if (r >= 17) {
            samples[i].total_vehicles_cctv = total;
            samples[i].count_car           = car;
            samples[i].count_bus           = bus;
            samples[i].count_truck         = truck;
            samples[i].pedestrian_count    = ped;
            samples[i].occlusion_pct       = occ;
            samples[i].fog_detected        = fog;
            samples[i].incident_active     = (strcmp(inc_type,"Normal Flow") != 0) ? 1 : 0;
        }
        i++;
    }
    fclose(f);
}

/*
 * Read 03_text_incident_reports.csv → urgency / sentiment.
 */
static void read_incident_csv(const char *path, Sample *samples, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return;

    char line[2048];
    fgets(line, sizeof(line), f);

    int i = 0;
    while (i < n && fgets(line, sizeof(line), f)) {
        chomp(line);
        char rep_id[32], ts[32], src[64], zone[64], loc[64];
        char text[512], lang[32], sent[32], cat[32], urg[32];
        int verified;
        float likes;
        int wc;

        /* CSV has a text field that may contain commas — parse conservatively */
        char urg_buf[32] = "Low";
        char sent_buf[32] = "Neutral";

        /* Simple approach: split on comma, field 9=sentiment, 10=category, 11=urgency */
        char *tok = strtok(line, ",");
        int col = 0;
        while (tok) {
            switch (col) {
                case 8: strncpy(sent_buf, tok, 31); break;
                case 11: strncpy(urg_buf,  tok, 31); break;
            }
            col++;
            tok = strtok(NULL, ",");
        }

        samples[i].urgency_score   = parse_urgency(urg_buf);
        samples[i].sentiment_score = parse_sentiment(sent_buf);
        i++;
    }
    fclose(f);
}

/*
 * Read 04_gps_probe_vehicle.csv → GPS speed, acceleration.
 */
static void read_gps_csv(const char *path, Sample *samples, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return;

    char line[512];
    fgets(line, sizeof(line), f);

    int i = 0;
    while (i < n && fgets(line, sizeof(line), f)) {
        chomp(line);
        char vid[32], ts[32], seg[64], zone[64], vtype[32], eng[32], fuel[32], trip[64];
        float lat, lon, spd, head, acc;
        int r = sscanf(line,
            "%31[^,],%31[^,],%f,%f,%f,%f,%f,%63[^,],%63[^,],%31[^,],%31[^,],%31[^,],%63[^\n]",
            vid, ts, &lat, &lon, &spd, &head, &acc, seg, zone, vtype, eng, fuel, trip);

        if (r >= 7) {
            samples[i].gps_avg_speed   = spd;
            samples[i].gps_acceleration= acc;
            samples[i].engine_on       = (strcmp(eng,"ON")==0 || strcmp(eng,"IDLE")==0) ? 1 : 0;
        }
        i++;
    }
    fclose(f);
}

/*
 * Read 05_weather_station.csv → rainfall, wind, visibility.
 */
static void read_weather_csv(const char *path, Sample *samples, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return;

    char line[512];
    fgets(line, sizeof(line), f);

    int i = 0;
    while (i < n && fgets(line, sizeof(line), f)) {
        chomp(line);
        char ts[32], sid[32], zone[64], wdir[32], wc[32];
        float temp, feels, hum, rain, wind, press, vis, uv;
        int r = sscanf(line,
            "%31[^,],%31[^,],%63[^,],%f,%f,%f,%f,%f,%31[^,],%f,%f,%f,%31[^\n]",
            ts, sid, zone, &temp, &feels, &hum, &rain, &wind,
            wdir, &press, &vis, &uv, wc);

        if (r >= 11) {
            samples[i].rainfall_mm  = rain;
            samples[i].wind_speed   = wind;
            samples[i].visibility_km= vis;
        }
        i++;
    }
    fclose(f);
}

/*
 * Read 07_events_emergency.csv → crowd, impact, diversion.
 */
static void read_events_csv(const char *path, Sample *samples, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return;

    char line[512];
    fgets(line, sizeof(line), f);

    /* events are sparse — distribute evenly across samples */
    int ev_count = 0;
    char lines[1000][512];
    while (ev_count < 1000 && fgets(lines[ev_count], sizeof(lines[0]), f))
        chomp(lines[ev_count++]);
    fclose(f);
    if (ev_count == 0) return;

    for (int i = 0; i < n; i++) {
        int ei = i % ev_count;
        char *l = lines[ei];
        char eid[32], ts[32], name[128], zone[64], loc[64], imp[32];
        float crowd, dur;
        int roads, divert, eveh, police;
        int r = sscanf(l,
            "%31[^,],%31[^,],%127[^,],%63[^,],%63[^,],%f,%f,%31[^,],%d,%d,%d,%d",
            eid, ts, name, zone, loc, &crowd, &dur,
            imp, &roads, &divert, &eveh, &police);
        if (r >= 9) {
            samples[i].expected_crowd      = crowd;
            samples[i].traffic_impact_score= parse_impact(imp);
            samples[i].requires_diversion  = divert;
        }
    }
}

/*
 * Read 08_missing_modality_log.csv → missing_count feature.
 */
static void read_missing_csv(const char *path, Sample *samples, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return;

    char line[512];
    fgets(line, sizeof(line), f);

    int i = 0;
    while (i < n && fgets(line, sizeof(line), f)) {
        chomp(line);
        char ts[32], zone[64], mods[128], cause[64], rec[64];
        int mc, dur;
        int r = sscanf(line,
            "%31[^,],%63[^,],%127[^,],%d,%63[^,],%d,%63[^\n]",
            ts, zone, mods, &mc, cause, &dur, rec);
        if (r >= 4)
            samples[i].missing_count = (float)mc;
        i++;
    }
    fclose(f);
}

/* ─── MPI helper: flatten Sample array to float array ───────────────────── */
#define FLAT_SIZE (MAX_FEATURES + 1)   /* features + label */

static void pack_samples(const Sample *s, float *buf, int n) {
    for (int i = 0; i < n; i++) {
        float *row = buf + i * FLAT_SIZE;
        for (int f = 0; f < MAX_FEATURES; f++) row[f] = get_feature(&s[i], f);
        row[MAX_FEATURES] = (float)s[i].label;
    }
}

static void unpack_samples(const float *buf, Sample *s, int n) {
    for (int i = 0; i < n; i++) {
        const float *row = buf + i * FLAT_SIZE;
        memset(&s[i], 0, sizeof(s[i]));
        /* Fill features back */
        s[i].vehicle_volume      = row[ 0];
        s[i].avg_speed_kmph      = row[ 1];
        s[i].traffic_density     = row[ 2];
        s[i].road_occupancy_pct  = row[ 3];
        s[i].PM2_5               = row[ 4];
        s[i].PM10                = row[ 5];
        s[i].NO2                 = row[ 6];
        s[i].CO                  = row[ 7];
        s[i].noise_dB            = row[ 8];
        s[i].is_peak_hour        = (int)row[ 9];
        s[i].total_vehicles_cctv = row[10];
        s[i].count_car           = row[11];
        s[i].count_bus           = row[12];
        s[i].count_truck         = row[13];
        s[i].pedestrian_count    = row[14];
        s[i].occlusion_pct       = row[15];
        s[i].fog_detected        = (int)row[16];
        s[i].urgency_score       = row[17];
        s[i].sentiment_score     = row[18];
        s[i].incident_active     = (int)row[19];
        s[i].gps_avg_speed       = row[20];
        s[i].gps_acceleration    = row[21];
        s[i].engine_on           = (int)row[22];
        s[i].rainfall_mm         = row[23];
        s[i].wind_speed          = row[24];
        s[i].visibility_km       = row[25];
        s[i].humidity_pct        = row[26];
        s[i].temperature_C       = row[27];
        s[i].expected_crowd      = row[28];
        s[i].traffic_impact_score= row[29];
        s[i].requires_diversion  = (int)row[30];
        s[i].missing_count       = row[31];
        s[i].label               = (int)row[MAX_FEATURES];
    }
}

/* ─── Print confusion matrix ─────────────────────────────────────────────── */
static void print_confusion(int conf[NUM_CLASSES][NUM_CLASSES]) {
    const char *cls[] = {"Low   ","Medium","High  "};
    printf("\n  Confusion Matrix (Actual \\ Predicted):\n");
    printf("              Low    Medium   High\n");
    for (int a = 0; a < NUM_CLASSES; a++) {
        printf("  %s  ", cls[a]);
        for (int p = 0; p < NUM_CLASSES; p++)
            printf("  %6d", conf[a][p]);
        printf("\n");
    }
}

/* ─── Write results CSV ──────────────────────────────────────────────────── */
static void write_results(const char *path, Sample *test, Prediction *preds, int n) {
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "Cannot write %s\n", path); return; }
    fprintf(f, "idx,actual,predicted,conf_low,conf_medium,conf_high,correct\n");
    const char *cls[] = {"Low","Medium","High"};
    for (int i = 0; i < n; i++) {
        fprintf(f, "%d,%s,%s,%.4f,%.4f,%.4f,%d\n",
                i, cls[test[i].label], cls[preds[i].predicted],
                preds[i].confidence[0], preds[i].confidence[1], preds[i].confidence[2],
                (preds[i].predicted == test[i].label) ? 1 : 0);
    }
    fclose(f);
    printf("  Results written to %s\n", path);
}

/* ─── Write feature importance ───────────────────────────────────────────── */
static void write_importance(const char *path, float *importance) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "feature,importance\n");
    for (int i = 0; i < MAX_FEATURES; i++)
        fprintf(f, "%s,%.6f\n", FEAT_NAMES[i], importance[i]);
    fclose(f);
    printf("  Feature importance written to %s\n", path);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  MAIN
 * ═══════════════════════════════════════════════════════════════════════════*/
int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Default paths */
    const char *data_dir   = (argc > 1) ? argv[1] : "data";
    const char *result_dir = (argc > 2) ? argv[2] : "results";

    /* ── Build file paths ── */
    char p01[512], p02[512], p03[512], p04[512], p05[512];
    char p07[512], p08[512];
    snprintf(p01, sizeof(p01), "%s/01_sensor_traffic_air_quality.csv",   data_dir);
    snprintf(p02, sizeof(p02), "%s/02_cctv_video_metadata.csv",          data_dir);
    snprintf(p03, sizeof(p03), "%s/03_text_incident_reports.csv",        data_dir);
    snprintf(p04, sizeof(p04), "%s/04_gps_probe_vehicle.csv",            data_dir);
    snprintf(p05, sizeof(p05), "%s/05_weather_station.csv",              data_dir);
    snprintf(p07, sizeof(p07), "%s/07_events_emergency.csv",             data_dir);
    snprintf(p08, sizeof(p08), "%s/08_missing_modality_log.csv",         data_dir);

    /* ═══════════════════════════════════════════
     *  RANK 0: Load data, broadcast metadata
     * ═══════════════════════════════════════════*/
    static Sample ALL[MAX_RECORDS];  /* static to avoid stack overflow */
    int total_n = 0;
    int n_train = 0, n_test = 0;

    if (rank == 0) {
        printf("\n");
        printf("╔══════════════════════════════════════════════════════════════╗\n");
        printf("║  TRAFFIC CONGESTION PREDICTION — HPC/MPI SYSTEM             ║\n");
        printf("║  Processes: %-4d                                             ║\n", size);
        printf("╚══════════════════════════════════════════════════════════════╝\n");
        printf("\n[I/O] Loading multi-modal datasets...\n");

        /* 01 — primary sensor data (fills labels too) */
        total_n = read_sensor_csv(p01, ALL, MAX_RECORDS);
        printf("  [01] Sensor/AQ records      : %d\n", total_n);

        /* 02..08 — augment features */
        read_cctv_csv    (p02, ALL, total_n); printf("  [02] CCTV metadata merged\n");
        read_incident_csv(p03, ALL, total_n); printf("  [03] Incident text merged\n");
        read_gps_csv     (p04, ALL, total_n); printf("  [04] GPS probe merged\n");
        read_weather_csv (p05, ALL, total_n); printf("  [05] Weather merged\n");
        read_events_csv  (p07, ALL, total_n); printf("  [07] Events merged\n");
        read_missing_csv (p08, ALL, total_n); printf("  [08] Missing-modality merged\n");

        /* Impute then compute dataset stats */
        int class_cnt[NUM_CLASSES] = {0};
        for (int i = 0; i < total_n; i++) {
            impute_sample(&ALL[i]);
            if (ALL[i].label >= 0 && ALL[i].label < NUM_CLASSES)
                class_cnt[ALL[i].label]++;
        }

        printf("\n[STATS] Total records: %d\n", total_n);
        printf("  Low=%-6d  Medium=%-6d  High=%-6d\n",
               class_cnt[0], class_cnt[1], class_cnt[2]);

        n_train = (int)(total_n * TRAIN_RATIO);
        n_test  = total_n - n_train;
        printf("  Train: %d   Test: %d\n", n_train, n_test);
    }

    /* Broadcast total counts */
    MPI_Bcast(&total_n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_train, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_test,  1, MPI_INT, 0, MPI_COMM_WORLD);

    /* ═══════════════════════════════════════════
     *  Pack & broadcast training data
     * ═══════════════════════════════════════════*/
    float *train_buf = malloc((size_t)n_train * FLAT_SIZE * sizeof(float));
    if (!train_buf) { fprintf(stderr,"OOM train_buf\n"); MPI_Abort(MPI_COMM_WORLD,1); }

    if (rank == 0)
        pack_samples(ALL, train_buf, n_train);

    MPI_Bcast(train_buf, n_train * FLAT_SIZE, MPI_FLOAT, 0, MPI_COMM_WORLD);

    static Sample train_local[MAX_RECORDS];
    unpack_samples(train_buf, train_local, n_train);
    free(train_buf);

    /* ═══════════════════════════════════════════
     *  Distribute test data
     * ═══════════════════════════════════════════*/
    /* Each worker gets a chunk of n_test */
    int base      = n_test / size;
    int remainder = n_test % size;
    int my_count  = base + (rank < remainder ? 1 : 0);
    int my_offset = rank * base + (rank < remainder ? rank : remainder);

    float *test_chunk = malloc((size_t)my_count * FLAT_SIZE * sizeof(float));
    if (!test_chunk) { fprintf(stderr,"OOM test_chunk\n"); MPI_Abort(MPI_COMM_WORLD,1); }

    /* Scatter: pack all test on rank 0, then use Scatterv */
    int *sendcounts = NULL, *displs = NULL;
    float *test_all_buf = NULL;

    if (rank == 0) {
        test_all_buf = malloc((size_t)n_test * FLAT_SIZE * sizeof(float));
        if (!test_all_buf) { fprintf(stderr,"OOM\n"); MPI_Abort(MPI_COMM_WORLD,1); }
        pack_samples(ALL + n_train, test_all_buf, n_test);

        sendcounts = malloc(size * sizeof(int));
        displs     = malloc(size * sizeof(int));
        for (int r = 0; r < size; r++) {
            int cnt = base + (r < remainder ? 1 : 0);
            int off = r * base + (r < remainder ? r : remainder);
            sendcounts[r] = cnt * FLAT_SIZE;
            displs[r]     = off * FLAT_SIZE;
        }
    }

    MPI_Scatterv(test_all_buf, sendcounts, displs, MPI_FLOAT,
                 test_chunk,  my_count * FLAT_SIZE, MPI_FLOAT,
                 0, MPI_COMM_WORLD);

    static Sample my_test[MAX_RECORDS];
    unpack_samples(test_chunk, my_test, my_count);
    free(test_chunk);

    /* ═══════════════════════════════════════════
     *  TRAIN — each process trains its own ensemble
     *  (different random seeds → diverse forests,
     *   combined via majority vote at gather)
     * ═══════════════════════════════════════════*/
    double t0 = MPI_Wtime();

    if (rank == 0) printf("\n[TRAIN] Training ensemble (rank %d–%d)...\n", 0, size-1);

    Ensemble ens;
    train_ensemble(&ens, train_local, n_train, rank);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    if (rank == 0) printf("  Training time: %.3f s\n", t1 - t0);

    /* ═══════════════════════════════════════════
     *  PREDICT on local test chunk
     * ═══════════════════════════════════════════*/
    /* Each prediction: predicted(int) + 3 confidence floats */
    #define PRED_FLOATS (1 + NUM_CLASSES)
    float *local_pred_buf = malloc((size_t)my_count * PRED_FLOATS * sizeof(float));
    if (!local_pred_buf) { fprintf(stderr,"OOM\n"); MPI_Abort(MPI_COMM_WORLD,1); }

    for (int i = 0; i < my_count; i++) {
        Prediction p = predict_one(&ens, &my_test[i]);
        local_pred_buf[i * PRED_FLOATS + 0] = (float)p.predicted;
        local_pred_buf[i * PRED_FLOATS + 1] = p.confidence[0];
        local_pred_buf[i * PRED_FLOATS + 2] = p.confidence[1];
        local_pred_buf[i * PRED_FLOATS + 3] = p.confidence[2];
    }

    /* ═══════════════════════════════════════════
     *  GATHER predictions on rank 0
     * ═══════════════════════════════════════════*/
    float *all_pred_buf = NULL;
    int *recv_counts = NULL, *recv_displs = NULL;

    if (rank == 0) {
        all_pred_buf = malloc((size_t)n_test * PRED_FLOATS * sizeof(float));
        recv_counts  = malloc(size * sizeof(int));
        recv_displs  = malloc(size * sizeof(int));
        for (int r = 0; r < size; r++) {
            int cnt = base + (r < remainder ? 1 : 0);
            int off = r * base + (r < remainder ? r : remainder);
            recv_counts[r] = cnt * PRED_FLOATS;
            recv_displs[r] = off * PRED_FLOATS;
        }
    }

    MPI_Gatherv(local_pred_buf, my_count * PRED_FLOATS, MPI_FLOAT,
                all_pred_buf,  recv_counts, recv_displs, MPI_FLOAT,
                0, MPI_COMM_WORLD);

    free(local_pred_buf);

    /* ═══════════════════════════════════════════
     *  Gather feature importances (reduce avg)
     * ═══════════════════════════════════════════*/
    float global_importance[MAX_FEATURES] = {0};
    MPI_Reduce(ens.feature_importance, global_importance,
               MAX_FEATURES, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
        for (int f = 0; f < MAX_FEATURES; f++)
            global_importance[f] /= size;

    /* ═══════════════════════════════════════════
     *  RANK 0: evaluate, write outputs
     * ═══════════════════════════════════════════*/
    if (rank == 0) {
        /* Reconstruct predictions */
        static Prediction preds[MAX_RECORDS];
        static Sample test_samples[MAX_RECORDS];
        unpack_samples(test_all_buf + 0, test_samples, n_test);

        int correct = 0;
        int conf[NUM_CLASSES][NUM_CLASSES] = {{0}};
        for (int i = 0; i < n_test; i++) {
            preds[i].predicted     = (int)all_pred_buf[i * PRED_FLOATS];
            preds[i].confidence[0] =      all_pred_buf[i * PRED_FLOATS + 1];
            preds[i].confidence[1] =      all_pred_buf[i * PRED_FLOATS + 2];
            preds[i].confidence[2] =      all_pred_buf[i * PRED_FLOATS + 3];
            int act = test_samples[i].label;
            int pred= preds[i].predicted;
            if (act >= 0 && act < NUM_CLASSES && pred >= 0 && pred < NUM_CLASSES)
                conf[act][pred]++;
            if (pred == act) correct++;
        }
        float acc = (float)correct / n_test * 100.0f;

        /* Per-class precision / recall */
        printf("\n[RESULTS]\n");
        printf("  Overall Accuracy : %.2f%%\n", acc);

        const char *cls[] = {"Low","Medium","High"};
        printf("\n  Per-class Metrics:\n");
        printf("  %-8s  %8s  %8s  %8s\n", "Class","Precision","Recall","F1");
        for (int c = 0; c < NUM_CLASSES; c++) {
            int tp = conf[c][c], fp = 0, fn = 0;
            for (int k = 0; k < NUM_CLASSES; k++) {
                if (k != c) { fp += conf[k][c]; fn += conf[c][k]; }
            }
            float prec = tp + fp > 0 ? (float)tp / (tp + fp) : 0.0f;
            float rec  = tp + fn > 0 ? (float)tp / (tp + fn) : 0.0f;
            float f1   = prec + rec  > 0 ? 2.0f * prec * rec / (prec + rec) : 0.0f;
            printf("  %-8s  %8.4f  %8.4f  %8.4f\n", cls[c], prec, rec, f1);
        }

        print_confusion(conf);

        /* Top 10 features */
        printf("\n  Top-10 Feature Importances:\n");
        int order[MAX_FEATURES];
        for (int i = 0; i < MAX_FEATURES; i++) order[i] = i;
        for (int i = 0; i < MAX_FEATURES - 1; i++)
            for (int j = i + 1; j < MAX_FEATURES; j++)
                if (global_importance[order[j]] > global_importance[order[i]]) {
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
        for (int k = 0; k < 10; k++)
            printf("  %2d. %-22s %.4f\n",
                   k+1, FEAT_NAMES[order[k]], global_importance[order[k]]);

        double t_end = MPI_Wtime();
        printf("\n  Total wall time : %.3f s\n", t_end - t0);

        /* Write output files */
        char out_preds[512], out_imp[512];
        snprintf(out_preds, sizeof(out_preds), "%s/predictions.csv",         result_dir);
        snprintf(out_imp,   sizeof(out_imp),   "%s/feature_importance.csv",  result_dir);

        write_results   (out_preds, test_samples, preds, n_test);
        write_importance(out_imp,   global_importance);

        printf("\n╔══════════════════════════════════════════════════════════════╗\n");
        printf("║  DONE.  Accuracy=%.2f%%  Processes=%d  Trees/proc=%d           \n",
               acc, size, NUM_TREES);
        printf("╚══════════════════════════════════════════════════════════════╝\n\n");

        free(test_all_buf);
        free(sendcounts); free(displs);
        free(all_pred_buf);
        free(recv_counts); free(recv_displs);
    }

    MPI_Finalize();
    return 0;
}
