# -*- coding: utf-8 -*-
"""
E7: Hamilton Filter (h, p) Sensitivity Grid
    h ∈ {6, 12, 24}  (monthly; h=24 is the monthly equivalent of Hamilton 2018 quarterly h=8)
    p ∈ {4, 8, 12}

For each (h, p): re-decompose raw data → recompute RAW_OFFSET → run 10 streams × 3 learners
Comparison: sync-mild vs noaug, same 60 rolling OOS origins.
Output: E7_hamilton_sensitivity.csv
"""
import os, sys
import numpy as np
import pandas as pd
import quantecon as qe
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

# ── paths ─────────────────────────────────────────────────────────────
CSV  = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPI_Features_data_Final.csv')
OUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

WIN      = 120
N_OOS    = 60
NCOPIES  = 1
NSTREAMS = 10

def log(msg): print(msg, flush=True)

def get_models():
    return {
        'LR':  LinearRegression(),
        'RF':  RandomForestRegressor(n_estimators=200, max_depth=5,
                                     random_state=pc.MASTER_SEED, n_jobs=-1),
        'XGB': XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            random_state=pc.MASTER_SEED, verbosity=0),
    }

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

# ── load raw log-transformed data (shared across all h/p cells) ───────
log("Loading raw data …")
raw_df = pd.read_csv(CSV)
date_col = 'sasdate' if 'sasdate' in raw_df.columns else 'Date'
df_features = raw_df.drop(columns=[date_col])

df_log_full = df_features.copy()
for col in pc.LOG_COLUMNS:
    df_log_full[col] = np.log(df_log_full[col])

df_dlog_full = df_log_full.diff()   # first-difference log (shared)

# ── re-decompose with custom h, p ─────────────────────────────────────
def decompose_hp(h, p):
    """Return RAW_OFFSET for given h, p using quantecon Hamilton filter."""
    cycles = {}
    for col in df_log_full.columns:
        cycle, _ = qe.hamilton_filter(df_log_full[col].values, h=h, p=p)
        cycles[col] = cycle
    df_stat = pd.DataFrame(cycles).dropna()
    n_drop = len(df_log_full) - len(df_stat)
    return n_drop  # = RAW_OFFSET

# ── compute lag structure once (using baseline h=6, p=4) ─────────────
log("Computing baseline lag structure (h=6, p=4) …")
D_base = pc.load_and_decompose(CSV)
df_log_base = D_base['df_log']
N_base = len(D_base['df_stationary'])
RAW_OFFSET_BASE = len(df_log_base) - N_base

pre_window = df_dlog_full.iloc[RAW_OFFSET_BASE: RAW_OFFSET_BASE + N_base - N_OOS].dropna()
cands = pc.candidate_lags(pre_window, target=pc.TARGET)
LAGS_BASE = pc.sbic_stepwise(pre_window, cands, target=pc.TARGET)
CORE_COLS = sorted(set(list(LAGS_BASE.keys()) + [pc.TARGET]))

log(f"  Core cols: {CORE_COLS}")

# ── single rolling-origin evaluation for given (h,p,kind) ─────────────
def eval_cell(h, p, kind, stream_id, raw_offset, y_true, lags):
    """One stream of 60 rolling origins for a specific (h,p) grid cell."""
    oos_start = len(df_log_full) - raw_offset - N_OOS  # index in df_stat
    oos_range = list(range(oos_start, oos_start + N_OOS))
    models = get_models()
    preds = {m: [] for m in models}

    for t in oos_range:
        raw_t  = raw_offset + t
        lo     = max(1, raw_t - WIN)
        panel  = df_dlog_full.iloc[lo:raw_t].reset_index(drop=True)
        anchor = df_log_full[pc.TARGET].iloc[raw_t - 1]

        panel_core   = panel[CORE_COLS]
        placeholder  = pd.DataFrame({c: [0.0] for c in panel_core.columns})
        X_te, _      = pc.make_test_features(panel_core, placeholder, lags)
        X0, y0       = pc.make_features(panel_core, lags, target=pc.TARGET)

        rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t + stream_id * 1_000_000)

        if kind == 'noaug':
            Xtr, ytr = X0, y0
        else:
            df_aug = pc.augment_flex(panel_core, 'sync', intensity='mild', rng=rng)
            Xa, ya = pc.make_features(df_aug, lags, target=pc.TARGET)
            Xtr = pd.concat([X0, Xa], ignore_index=True)
            ytr = pd.concat([y0, ya], ignore_index=True)

        for mname, model in models.items():
            model.fit(Xtr, ytr)
            preds[mname].append(float(np.exp(anchor + model.predict(X_te)[0])))

    return preds

# ── main grid loop ─────────────────────────────────────────────────────
H_GRID = [6, 12, 24]
P_GRID = [4, 8, 12]

rows_e7 = []

for h in H_GRID:
    for p in P_GRID:
        log(f"\n── h={h}, p={p} ──")
        raw_offset = decompose_hp(h, p)
        log(f"   RAW_OFFSET={raw_offset}, OOS absolute start={len(df_log_full)-N_OOS}")

        # Y_TRUE for this (h,p) uses the same raw prices
        oos_start = len(df_log_full) - raw_offset - N_OOS
        oos_range_hp = list(range(oos_start, oos_start + N_OOS))
        y_true_hp = np.array([df_features[pc.TARGET].iloc[raw_offset + t]
                               for t in oos_range_hp])

        for kind in ['noaug', 'sync_mild']:
            for s in range(NSTREAMS):
                preds = eval_cell(h, p, kind, s, raw_offset, y_true_hp, LAGS_BASE)
                for model_name, pred_list in preds.items():
                    rows_e7.append(dict(
                        h=h, p=p, Kind=kind, Stream=s, Model=model_name,
                        RMSE=rmse(y_true_hp, pred_list),
                        RAW_OFFSET=raw_offset,
                    ))
        # quick progress summary
        tmp = pd.DataFrame(rows_e7)
        cell = tmp[(tmp.h == h) & (tmp.p == p)]
        log(cell.groupby(['Kind','Model'])['RMSE'].mean().round(4).to_string())

        # ── save intermediate after each (h,p) cell ───────────────────────
        pd.DataFrame(rows_e7).to_csv(f"{OUT}/E7_hamilton_sensitivity.csv", index=False)
        log(f"  ✓ saved {len(rows_e7)} rows so far")

df_e7 = pd.DataFrame(rows_e7)
df_e7.to_csv(f"{OUT}/E7_hamilton_sensitivity.csv", index=False)
log(f"\nE7 saved → {OUT}/E7_hamilton_sensitivity.csv  ({len(df_e7)} rows)")
log(df_e7.groupby(['h','p','Kind','Model'])['RMSE'].mean().round(4).to_string())

log("\nDone: E7")
