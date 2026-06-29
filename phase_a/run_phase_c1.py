# -*- coding: utf-8 -*-
"""
C1 — FORECAST COMBINATION: pha "buc tuong 0.79".
Ket hop ML(sync, seed-avg/per-stream) voi ARIMA/AO. Moi weight uoc luong real-time
(chi dung sai so cua cac origin TRUOC do).
Outputs: results/C1_combination.csv, C1_perstream.csv
"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import nnls
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
CSV = os.path.join(HERE, '..', 'CPI_Features_data_Final.csv')
N_OOS, WIN, NCOPIES, R_STREAMS = 60, 120, 5, 20
MIN_HIST = 12   # so origin toi thieu truoc khi dung weights uoc luong

t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

# ---------- Load cached seed-averaged predictions ----------
P = pd.read_csv(f"{OUT}/E4a_predictions.csv")
y = P['y_true'].values
legs = {
    'syncXGB': P['sync|XGBoost'].values,
    'syncRF': P['sync|RandomForest'].values,
    'syncLR': P['sync|LinearReg'].values,
}
legs['ML3'] = (legs['syncXGB'] + legs['syncRF'] + legs['syncLR']) / 3

# ---------- Regenerate ARIMA + AO (real-time, nhu E4e) ----------
log("ARIMA/AO per-origin ...")
D = pc.load_and_decompose(CSV)
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total
oos_range = list(range(N_total - N_OOS, N_total))
log_cpi = df_log[pc.TARGET]
ao, ar = [], []
for t in oos_range:
    hist = log_cpi.iloc[:RAW_OFFSET + t]
    ao.append(float(np.exp(hist.iloc[-1] + hist.diff().dropna().iloc[-12:].mean())))
    r = sm.tsa.SARIMAX(hist, order=(2, 1, 3), trend='c').fit(disp=False)
    ar.append(float(np.exp(r.forecast(1).iloc[0])))
legs['ARIMA'] = np.array(ar)
legs['AO'] = np.array(ao)
y_naive = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t - 1] for t in oos_range])
e_naive = y - y_naive

def rmse(p): return float(np.sqrt(np.mean((y - np.asarray(p)) ** 2)))
log(f"legs RMSE: " + ", ".join(f"{k}={rmse(v):.4f}" for k, v in legs.items()))

# ---------- Combination schemes (real-time weights) ----------
def combo_equal(names):
    return np.mean([legs[n] for n in names], axis=0)

def combo_invmse(names, window=None):
    """w_i(t) ∝ 1/MSE_i tren cac origin < t (expanding; equal khi chua du MIN_HIST)."""
    F = np.column_stack([legs[n] for n in names])
    out = np.zeros(N_OOS)
    for j in range(N_OOS):
        if j < MIN_HIST:
            w = np.ones(len(names)) / len(names)
        else:
            lo = 0 if window is None else max(0, j - window)
            mse = np.mean((y[lo:j, None] - F[lo:j]) ** 2, axis=0)
            w = (1 / mse); w = w / w.sum()
        out[j] = F[j] @ w
    return out

def combo_gr(names, window=None):
    """Granger-Ramanathan: NNLS tren cac origin < t, chuan hoa tong=1."""
    F = np.column_stack([legs[n] for n in names])
    out = np.zeros(N_OOS)
    for j in range(N_OOS):
        if j < MIN_HIST:
            w = np.ones(len(names)) / len(names)
        else:
            lo = 0 if window is None else max(0, j - window)
            w, _ = nnls(F[lo:j], y[lo:j])
            w = np.ones(len(names)) / len(names) if w.sum() == 0 else w / w.sum()
        out[j] = F[j] @ w
    return out

pools = {
    'EW{syncXGB,ARIMA}': combo_equal(['syncXGB', 'ARIMA']),
    'EW{syncRF,ARIMA}': combo_equal(['syncRF', 'ARIMA']),
    'EW{ML3,ARIMA}': combo_equal(['ML3', 'ARIMA']),
    'EW{syncXGB,ARIMA,AO}': combo_equal(['syncXGB', 'ARIMA', 'AO']),
    'EW{ML3,ARIMA,AO}': combo_equal(['ML3', 'ARIMA', 'AO']),
    'InvMSE{syncXGB,ARIMA}': combo_invmse(['syncXGB', 'ARIMA']),
    'InvMSE{ML3,ARIMA,AO}': combo_invmse(['ML3', 'ARIMA', 'AO']),
    'GR{syncXGB,ARIMA}': combo_gr(['syncXGB', 'ARIMA']),
    'GR{ML3,ARIMA,AO}': combo_gr(['ML3', 'ARIMA', 'AO']),
}

rows = []
e_ar = y - legs['ARIMA']
e_ao = y - legs['AO']
for name, p in pools.items():
    e_c = y - p
    dm_ar, p_ar = pc.dm_test_hln(e_c, e_ar)
    dm_ao, p_ao = pc.dm_test_hln(e_c, e_ao)
    best_ml = 'syncRF' if 'syncRF' in name else ('ML3' if 'ML3' in name else 'syncXGB')
    dm_ml, p_ml = pc.dm_test_hln(e_c, y - legs[best_ml])
    rows.append(dict(Pool=name, RMSE=rmse(p), U2=rmse(p) / np.sqrt(np.mean(e_naive**2)),
                     DM_vs_ARIMA=dm_ar, p_vs_ARIMA=p_ar,
                     DM_vs_AO=dm_ao, p_vs_AO=p_ao, DM_vs_MLleg=dm_ml, p_vs_MLleg=p_ml))
for name in ['ARIMA', 'AO', 'syncXGB', 'syncRF', 'ML3']:
    rows.append(dict(Pool=f'[leg] {name}', RMSE=rmse(legs[name]),
                     U2=rmse(legs[name]) / np.sqrt(np.mean(e_naive**2)),
                     DM_vs_ARIMA=np.nan, p_vs_ARIMA=np.nan, DM_vs_AO=np.nan,
                     p_vs_AO=np.nan, DM_vs_MLleg=np.nan, p_vs_MLleg=np.nan))
df_c1 = pd.DataFrame(rows).sort_values('RMSE')
df_c1.to_csv(f"{OUT}/C1_combination.csv", index=False)
log("C1 pools:\n" + df_c1.round(4).to_string(index=False))

# Holm tren family cac pool (p_vs_ARIMA, chi cac pool)
fam = df_c1[~df_c1.Pool.str.startswith('[leg]')][['Pool', 'p_vs_ARIMA']].sort_values('p_vs_ARIMA').reset_index(drop=True)
adj, run = [], 0.0
m = len(fam)
for i, pv in enumerate(fam.p_vs_ARIMA):
    run = max(run, (m - i) * pv); adj.append(min(1.0, run))
fam['p_holm'] = adj
fam.to_csv(f"{OUT}/C1_holm.csv", index=False)
log("Holm (vs ARIMA):\n" + fam.round(4).to_string(index=False))

# ---------- Per-stream robustness cho pool tot nhat (EW sync-ML + ARIMA) ----------
log("Per-stream sync-XGB + sync-RF (20 streams) cho seed-robustness ...")
df_dlog_full = df_log.diff()
pre_raw_end = RAW_OFFSET + N_total - N_OOS
import json
lags_e1 = json.load(open(f"{OUT}/E1_lags.json"))
core_e1 = sorted(set(list(lags_e1.keys()) + [pc.TARGET]))

def get_model(name):
    return {'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                    subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
            'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)}[name]

def stream_preds(stream, mname):
    preds = []
    for j, t in enumerate(oos_range):
        raw_t = RAW_OFFSET + t
        panel = df_dlog_full.iloc[max(1, raw_t - WIN):raw_t].reset_index(drop=True)
        placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
        X_te, _ = pc.make_test_features(panel, placeholder, lags_e1)
        anchor = df_log[pc.TARGET].iloc[raw_t - 1]
        rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t + stream * 1_000_000)
        X0, y0 = pc.make_features(panel, lags_e1)
        Xs, ys = [X0], [y0]
        for _ in range(NCOPIES):
            df_aug = pc.augment_flex(panel[core_e1], 'sync', intensity='mild', rng=rng)
            Xa, ya = pc.make_features(df_aug, lags_e1)
            Xs.append(Xa); ys.append(ya)
        model = get_model(mname)
        model.fit(pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True))
        preds.append(float(np.exp(anchor + model.predict(X_te)[0])))
    return np.array(preds)

ps_rows = []
for mname in ['XGBoost', 'RandomForest']:
    beat = 0
    for r in range(R_STREAMS):
        ml = stream_preds(r, mname)
        combo = (ml + legs['ARIMA']) / 2
        e_c = y - combo
        dm, pv = pc.dm_test_hln(e_c, e_ar)
        if rmse(combo) < rmse(legs['ARIMA']): beat += 1
        ps_rows.append(dict(Model=mname, Stream=r, RMSE_ML=rmse(ml), RMSE_combo=rmse(combo),
                            DM_vs_ARIMA=dm, p_vs_ARIMA=pv))
    log(f"   {mname}: combo<ARIMA in {beat}/{R_STREAMS} streams")
df_ps = pd.DataFrame(ps_rows)
df_ps.to_csv(f"{OUT}/C1_perstream.csv", index=False)
agg = df_ps.groupby('Model').agg(RMSE_combo_mean=('RMSE_combo', 'mean'),
                                 RMSE_combo_sd=('RMSE_combo', 'std'),
                                 p_median=('p_vs_ARIMA', 'median'),
                                 frac_p_lt_05=('p_vs_ARIMA', lambda s: (s < .05).mean()),
                                 frac_p_lt_10=('p_vs_ARIMA', lambda s: (s < .10).mean()))
log("Per-stream summary:\n" + agg.round(4).to_string())
log("C1 HOAN TAT.")
