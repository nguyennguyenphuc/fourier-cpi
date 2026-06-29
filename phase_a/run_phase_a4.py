# -*- coding: utf-8 -*-
"""E3 — data-scarce regime: dlog h=1, train window CHỈ 120 tháng gần nhất.
Kiểm tra giả thuyết: augmentation giúp pipeline MẠNH khi THIẾU dữ liệu."""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

CSV = '../CPI_Features_data_Final.csv'
OUT = 'results'
N_OOS, TRAIN_WIN = 60, 120
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

def get_models():
    return {
        'LinearReg': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
    }

D = pc.load_and_decompose(CSV)
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total
oos_range = list(range(N_total - N_OOS, N_total))
y_true = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t] for t in oos_range])
y_naive1 = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t - 1] for t in oos_range])
e_naive = y_true - y_naive1

df_dlog_full = df_log.diff()
# Lag set: dung bo da chon pre-OOS tu E1 (tranh lookahead, nhat quan)
import json
lags_e1 = json.load(open(f'{OUT}/E1_lags.json'))
lags_e1 = {k: v for k, v in lags_e1.items()}
core_e1 = sorted(set(list(lags_e1.keys()) + [pc.TARGET]))
log(f"lags (tu E1): {lags_e1}")

def build_train_matrix(panel, scenario, intensity, n_copies, seed):
    X0, y0 = pc.make_features(panel, lags_e1)
    if scenario == 'baseline':
        return X0, y0
    Xs, ys = [X0], [y0]
    rng = np.random.default_rng(seed)
    for _ in range(n_copies):
        df_aug = pc.augment(panel[core_e1], scenario, intensity=intensity, rng=rng)
        Xa, ya = pc.make_features(df_aug, lags_e1)
        Xs.append(Xa); ys.append(ya)
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)

configs = [('baseline', None, 0)] + [(s, i, v) for s in ['chaos', 'warper', 'sync']
                                     for i in ['mild', 'strong'] for v in [1, 5]]
models_names = list(get_models().keys())
errs = {}
for scen, inten, vol in configs:
    key = f"{scen}|{inten}|{vol}"
    errs[key] = {m: [] for m in models_names}
    for j, t in enumerate(oos_range):
        raw_t = RAW_OFFSET + t
        panel = df_dlog_full.iloc[max(1, raw_t - TRAIN_WIN):raw_t].reset_index(drop=True)
        placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
        X_te, _ = pc.make_test_features(panel, placeholder, lags_e1)
        anchor = df_log[pc.TARGET].iloc[raw_t - 1]
        Xtr, ytr = build_train_matrix(panel, scen, inten or 'mild', vol, pc.MASTER_SEED * 1000 + t)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(anchor + model.predict(X_te)[0]))
            errs[key][mname].append(y_true[j] - yp)
    log(f"{key} xong")

rows = []
for key, d in errs.items():
    scen, inten, vol = key.split('|')
    for mname, e in d.items():
        e = np.array(e)
        m = pc.metrics(y_true, y_true - e, y_naive1)
        if scen != 'baseline':
            dm, pv = pc.dm_test_hln(e, np.array(errs['baseline|None|0'][mname]))
        else:
            dm, pv = np.nan, np.nan
        dm_n, pv_n = pc.dm_test_hln(e, e_naive)
        rows.append(dict(Scenario=scen, Intensity=inten, Volume=vol, Model=mname, **m,
                         DM_vs_baseline=dm, p_vs_baseline=pv, DM_vs_naive=dm_n, p_vs_naive=pv_n))
df_e3 = pd.DataFrame(rows)
df_e3.to_csv(f"{OUT}/E3_scarce_dlog.csv", index=False)
log("E3 xong:\n" + df_e3.round(4).to_string())
