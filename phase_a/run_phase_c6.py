# -*- coding: utf-8 -*-
"""
C6 (compact, defensive) — HYPERPARAMETER TUNING leakage-free.
Tune XGB/RF tren CUA SO VALIDATION PRE-OOS (60 thang truoc 4/2021, rolling-origin
mini-eval, khong cham OOS); sau do chay config tot nhat tren OOS (sync/120, 10 streams)
so voi config mac dinh va ARIMA. Stack ML3 da co tu C1 (0.8002 — thua syncXGB) — khong lap.
Output: results/C6_tuning.csv
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from itertools import product
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
CSV = os.path.join(HERE, '..', 'CPI_Features_data_Final.csv')
N_OOS, WIN, NCOPIES, R_STREAMS, N_VAL = 60, 120, 5, 10, 60

t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

D = pc.load_and_decompose(CSV)
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total
df_dlog_full = df_log.diff()
lags_e1 = json.load(open(f"{OUT}/E1_lags.json"))
core_e1 = sorted(set(list(lags_e1.keys()) + [pc.TARGET]))

def run_range(t_range, model_fn, aug, stream=0):
    preds, ys = [], []
    for t in t_range:
        raw_t = RAW_OFFSET + t
        panel = df_dlog_full.iloc[max(1, raw_t - WIN):raw_t].reset_index(drop=True)
        placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
        X_te, _ = pc.make_test_features(panel, placeholder, lags_e1)
        anchor = df_log[pc.TARGET].iloc[raw_t - 1]
        X0, y0 = pc.make_features(panel, lags_e1)
        if aug:
            rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t + stream * 1_000_000)
            Xs, ysl = [X0], [y0]
            for _ in range(NCOPIES):
                df_aug = pc.augment_flex(panel[core_e1], 'sync', intensity='mild', rng=rng)
                Xa, ya = pc.make_features(df_aug, lags_e1)
                Xs.append(Xa); ysl.append(ya)
            Xtr, ytr = pd.concat(Xs, ignore_index=True), pd.concat(ysl, ignore_index=True)
        else:
            Xtr, ytr = X0, y0
        m = model_fn()
        m.fit(Xtr, ytr)
        preds.append(float(np.exp(anchor + m.predict(X_te)[0])))
        ys.append(df_raw[pc.TARGET].iloc[raw_t])
    return np.array(preds), np.array(ys)

# ---- Tuning tren validation PRE-OOS (origins: N-120 .. N-61) ----
val_range = list(range(N_total - N_OOS - N_VAL, N_total - N_OOS))
log("Tuning XGB tren pre-OOS validation (sync aug, 1 stream) ...")
grid = list(product([3, 4, 6], [0.03, 0.05, 0.1], [300, 600]))
results = []
for depth, lr, n in grid:
    fn = lambda d=depth, l=lr, nn=n: XGBRegressor(n_estimators=nn, learning_rate=l, max_depth=d,
                                                  subsample=0.9, colsample_bytree=0.9,
                                                  random_state=42, n_jobs=-1)
    p, yv = run_range(val_range, fn, aug=True)
    r = float(np.sqrt(np.mean((yv - p) ** 2)))
    results.append((depth, lr, n, r))
    log(f"   depth={depth} lr={lr} n={n}: val RMSE={r:.4f}")
best = min(results, key=lambda x: x[3])
log(f"BEST: depth={best[0]} lr={best[1]} n={best[2]} (val {best[3]:.4f}); default=(4,0.05,300)")

# ---- Danh gia OOS: tuned vs default (sync, 10 streams) ----
oos_range = list(range(N_total - N_OOS, N_total))
y_true = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t] for t in oos_range])
rows = []
for label, (d_, l_, n_) in [('default', (4, 0.05, 300)), ('tuned', best[:3])]:
    fn = lambda dd=d_, ll=l_, nn=n_: XGBRegressor(n_estimators=nn, learning_rate=ll, max_depth=dd,
                                                  subsample=0.9, colsample_bytree=0.9,
                                                  random_state=42, n_jobs=-1)
    allp = []
    for r_ in range(R_STREAMS):
        p, _ = run_range(oos_range, fn, aug=True, stream=r_)
        allp.append(p)
    avg = np.mean(allp, axis=0)
    rmse_ = float(np.sqrt(np.mean((y_true - avg) ** 2)))
    rows.append(dict(Config=label, depth=d_, lr=l_, n=n_, RMSE_OOS_seedavg=rmse_,
                     RMSE_sd=float(np.std([np.sqrt(np.mean((y_true - p) ** 2)) for p in allp]))))
    log(f"OOS {label}: {rmse_:.4f}")
df_c6 = pd.DataFrame(rows)
df_c6.to_csv(f"{OUT}/C6_tuning.csv", index=False)
log("C6:\n" + df_c6.round(4).to_string(index=False))
log("C6 HOAN TAT.")
