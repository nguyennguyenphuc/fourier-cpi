"""
E8 Statistical Robustness Battery (fast version)
  E8a: Permutation test — N_PERM=49, 1 stream, XGB only
       null = random oversampling of original training rows (no FFT structure)
  E8b: Bootstrap CI for ΔMSE — loaded from E4a_predictions.csv (no refitting)
  E8c: Stream convergence — CONV_STREAMS=[5,10,20,30], N_REPS=2, sync_mild only

Outputs:
    results/E8a_permutation_test.csv   — per-scenario p-values (XGB, sync vs noaug)
    results/E8b_bootstrap_ci.csv       — CI table for 3 learners × scenarios
    results/E8c_stream_convergence.csv — convergence by n_streams
"""

import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

CSV  = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPI_Features_data_Final.csv')
OUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

log = lambda *a: (print(*a, flush=True))

# ─── Setup (mirrors run_e5_fraug_sweep.py exactly) ─────────────────────────
D = pc.load_and_decompose(CSV)
df_log        = D['df_log']
df_stationary = D['df_stationary']
RAW_OFFSET    = len(df_log) - len(df_stationary)

WIN     = 120
N_OOS   = 60
N_total = len(df_stationary)
oos_start = N_total - N_OOS
oos_range = list(range(oos_start, oos_start + N_OOS))

df_dlog_full = df_log.diff()   # df_log is already log-level; .diff() = log-return

# Load raw price data for Y_TRUE (predictions are exp(anchor + pred) = actual prices)
raw_df    = pd.read_csv(CSV)
date_col  = 'sasdate' if 'sasdate' in raw_df.columns else 'Date'
df_features = raw_df.drop(columns=[date_col])

# Lag selection on pre-OOS window (same as E5)
pre_window = df_dlog_full.iloc[RAW_OFFSET: RAW_OFFSET + N_total - N_OOS].dropna()
cands = pc.candidate_lags(pre_window, target=pc.TARGET)
LAGS  = pc.sbic_stepwise(pre_window, cands, target=pc.TARGET)
CORE_COLS = sorted(set(list(LAGS.keys()) + [pc.TARGET]))

# Y_TRUE must be raw prices (not log) because predictions are exp(anchor + model_pred)
Y_TRUE = np.array([df_features[pc.TARGET].iloc[RAW_OFFSET + t] for t in oos_range])

def get_models():
    return {
        'LinearReg':    LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=200, max_depth=5,
                                              random_state=pc.MASTER_SEED, n_jobs=-1),
        'XGBoost':      XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8,
                                     random_state=pc.MASTER_SEED, verbosity=0),
    }

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred))**2)))

# ─── Pre-cache per-origin data ──────────────────────────────────────────────
log("Loading data …")
log("Pre-caching per-origin data …")

def origin_data(t):
    raw_t = RAW_OFFSET + t
    lo    = max(1, raw_t - WIN)
    panel = df_dlog_full.iloc[lo:raw_t].reset_index(drop=True)
    panel_core = panel[CORE_COLS]
    anchor     = df_log[pc.TARGET].iloc[raw_t - 1]
    placeholder = pd.DataFrame({c: [0.0] for c in panel_core.columns})
    X_te, _    = pc.make_test_features(panel_core, placeholder, LAGS)
    X0, y0     = pc.make_features(panel_core, LAGS, target=pc.TARGET)
    return panel_core, X0, y0, X_te, anchor

CACHE = [origin_data(t) for t in oos_range]

# ─── E8b: Bootstrap CI — ALREADY DONE, skip ────────────────────────────────
log("\n=== E8b: Bootstrap CI — already exists, skipping ===")

# ─── E8c: Stream Convergence (optimized: train max_streams once, subsample) ──
log("\n=== E8c: Stream Convergence ===")

CONV_STREAMS = [5, 10, 20, 30]
N_REPS       = 2
MAX_STREAMS  = max(CONV_STREAMS)  # 30
rows_e8c     = []

mkeys = list(get_models().keys())

# Pre-train MAX_STREAMS × 2 reps of predictions for both scenarios
# preds_all[rep][scenario][model] = array (MAX_STREAMS, N_OOS)
log(f"  Pre-training {MAX_STREAMS} streams × 2 reps × 2 scenarios …")
preds_all = {}
for rep in range(N_REPS):
    preds_all[rep] = {}
    seed_offset = rep * 10_000_000
    for sc in ['sync_mild', 'noaug']:
        preds_all[rep][sc] = {m: np.zeros((MAX_STREAMS, N_OOS)) for m in mkeys}
        for s in range(MAX_STREAMS):
            models_s = get_models()
            for i, t in enumerate(oos_range):
                panel_c, X0, y0, X_te, anchor = CACHE[i]
                rng = np.random.default_rng(
                    pc.MASTER_SEED * 1000 + t + (s + seed_offset) * 1_000_000
                )
                if sc == 'noaug':
                    Xtr, ytr = X0, y0
                else:
                    df_aug = pc.augment_flex(panel_c, 'sync', intensity='mild', rng=rng)
                    Xa, ya = pc.make_features(df_aug, LAGS, target=pc.TARGET)
                    Xtr = pd.concat([X0, Xa], ignore_index=True)
                    ytr = pd.concat([y0, ya], ignore_index=True)
                for mname, model in models_s.items():
                    model.fit(Xtr, ytr)
                    preds_all[rep][sc][mname][s, i] = float(np.exp(anchor + model.predict(X_te)[0]))
            if (s + 1) % 10 == 0:
                log(f"    rep={rep} {sc}: {s+1}/{MAX_STREAMS} streams done")

# Now subsample for each n_streams
for n_str in CONV_STREAMS:
    for rep in range(N_REPS):
        for sc in ['sync_mild', 'noaug']:
            for mname in mkeys:
                avg_pred = preds_all[rep][sc][mname][:n_str].mean(axis=0)
                r = rmse(Y_TRUE, avg_pred)
                rows_e8c.append(dict(
                    n_streams=n_str, Rep=rep, Scenario=sc, Model=mname,
                    RMSE=round(r, 5),
                ))
    # save intermediate
    pd.DataFrame(rows_e8c).to_csv(f"{OUT}/E8c_stream_convergence.csv", index=False)
    log(f"  n_streams={n_str} done, {len(rows_e8c)} rows saved")

df_e8c = pd.DataFrame(rows_e8c)
df_e8c.to_csv(f"{OUT}/E8c_stream_convergence.csv", index=False)
log(f"E8c saved → {OUT}/E8c_stream_convergence.csv")
log(df_e8c.groupby(['n_streams', 'Scenario', 'Model'])['RMSE'].mean().round(4).to_string())

# ─── E8a: Permutation Test (XGB only, N_PERM=49) ──────────────────────────
log("\n=== E8a: Permutation Test (XGB, N_PERM=49) ===")

N_PERM        = 49
PERM_SCENARIO = 'sync'     # augmentation scenario to test
rows_e8a      = []

# First compute actual RMSE for sync_mild and noaug (1 stream each)
for scenario_name, aug_kind in [('sync_mild', 'sync'), ('noaug', None)]:
    models_act = get_models()
    preds_xgb  = []
    for i, t in enumerate(oos_range):
        panel_c, X0, y0, X_te, anchor = CACHE[i]
        rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t)
        if aug_kind is None:
            Xtr, ytr = X0, y0
        else:
            df_aug = pc.augment_flex(panel_c, aug_kind, intensity='mild', rng=rng)
            Xa, ya = pc.make_features(df_aug, LAGS, target=pc.TARGET)
            Xtr = pd.concat([X0, Xa], ignore_index=True)
            ytr = pd.concat([y0, ya], ignore_index=True)
        models_act['XGBoost'].fit(Xtr, ytr)
        preds_xgb.append(float(np.exp(anchor + models_act['XGBoost'].predict(X_te)[0])))
    actual_rmse = rmse(Y_TRUE, preds_xgb)
    log(f"  {scenario_name} actual RMSE (XGB): {actual_rmse:.4f}")

    # Permutation test: null = random resample of original X0 rows
    null_rmses = []
    rng_perm   = np.random.default_rng(pc.MASTER_SEED + 777)
    for perm in range(N_PERM):
        m_perm = get_models()['XGBoost']
        preds_null = []
        for i, t in enumerate(oos_range):
            panel_c, X0, y0, X_te, anchor = CACHE[i]
            n_orig = len(X0)
            idx    = rng_perm.integers(0, n_orig, size=n_orig)
            Xa     = X0.iloc[idx].reset_index(drop=True)
            ya     = y0.iloc[idx].reset_index(drop=True)
            Xtr    = pd.concat([X0, Xa], ignore_index=True)
            ytr    = pd.concat([y0, ya], ignore_index=True)
            m_perm.fit(Xtr, ytr)
            preds_null.append(float(np.exp(anchor + m_perm.predict(X_te)[0])))
        null_rmses.append(rmse(Y_TRUE, preds_null))
        if (perm + 1) % 10 == 0:
            log(f"    {scenario_name}: perm {perm+1}/{N_PERM}")

    p_val = float(sum(nr <= actual_rmse for nr in null_rmses)) / N_PERM
    rows_e8a.append(dict(
        Model='XGBoost',
        Scenario=scenario_name,
        RMSE_actual=round(actual_rmse, 5),
        RMSE_null_mean=round(float(np.mean(null_rmses)), 5),
        RMSE_null_sd=round(float(np.std(null_rmses)), 5),
        p_permutation=round(p_val, 3),
        N_perm=N_PERM,
    ))
    log(f"  → p_perm={p_val:.3f}  null mean={np.mean(null_rmses):.4f} ± {np.std(null_rmses):.4f}")
    # save intermediate after each scenario
    pd.DataFrame(rows_e8a).to_csv(f"{OUT}/E8a_permutation_test.csv", index=False)

df_e8a = pd.DataFrame(rows_e8a)
df_e8a.to_csv(f"{OUT}/E8a_permutation_test.csv", index=False)
log(f"E8a saved → {OUT}/E8a_permutation_test.csv")

log("\n=== E8 COMPLETE ===")
