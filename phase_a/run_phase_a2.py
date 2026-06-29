# -*- coding: utf-8 -*-
"""
Phase A runner v2 — ROLLING-ORIGIN với Hamilton filter REAL-TIME.

Khác run_phase_a.py (v1):
  - Tại mỗi origin t: refit Hamilton regression CHỈ trên dữ liệu đến t-1
    (loại coefficient leakage của full-sample filter).
  - Trend tại t được TÍNH TRỰC TIẾP từ quan sát t-6..t-9 (không extrapolate).
  - P3rt: core ablation | P4rt: modeling-space (hamilton_rt) | P5rt: sensitivity.
Chẩn đoán bổ sung: phân rã sai số = lỗi dự báo cycle vs lỗi tái tạo trend.
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPI_Features_data_Final.csv')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

N_OOS = 60
t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

def get_models():
    return {
        'LinearReg': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
    }

log("Load ...")
D = pc.load_and_decompose(CSV)
df_raw, df_log = D['df_raw'], D['df_log']
df_stat_full, dates = D['df_stationary'], D['dates_valid']
N_total = len(df_stat_full)
RAW_OFFSET = len(df_log) - N_total

# Lag set: chọn trên cycle real-time PRE-OOS (fit Hamilton đến trước OOS)
pre_raw_end = RAW_OFFSET + N_total - N_OOS
cyc_pre, _ = pc.realtime_stationary_panel(df_log.iloc[:pre_raw_end], list(df_log.columns))
lags_ro = pc.sbic_stepwise(cyc_pre, pc.candidate_lags(cyc_pre))
log(f"lags (pre-OOS, realtime cycles): {lags_ro}")
json.dump(lags_ro, open(f"{OUT}/P3rt_lags.json", 'w'))
core_cols = list(lags_ro.keys())
need_cols = sorted(set(core_cols + [pc.TARGET]))

def build_train_matrix(df_cyc, lags, scenario, intensity, n_copies, seed):
    X0, y0 = pc.make_features(df_cyc, lags)
    if scenario == 'baseline' or n_copies == 0:
        return X0, y0
    Xs, ys = [X0], [y0]
    rng = np.random.default_rng(seed)
    for _ in range(n_copies):
        df_aug = pc.augment(df_cyc[core_cols], scenario, intensity=intensity, rng=rng)
        Xa, ya = pc.make_features(df_aug, lags)
        Xs.append(Xa); ys.append(ya)
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)

# =====================================================================
# Precompute panel real-time tại mỗi origin (dùng chung P3rt/P5rt)
# =====================================================================
log("Precompute real-time cycles cho 60 origins ...")
panels = {}      # t -> (df_cyc_hist, trend_next_target, cycle_actual_t_for_diag)
for t in range(N_total - N_OOS, N_total):
    raw_t = RAW_OFFSET + t
    hist = df_log.iloc[:raw_t]                      # den t-1
    df_cyc, trend_next = pc.realtime_stationary_panel(hist, need_cols)
    panels[t] = (df_cyc, trend_next[pc.TARGET])
log(f"   xong ({time.time()-t0:.0f}s)")

y_true_ro = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t] for t in range(N_total - N_OOS, N_total)])
y_naive_ro = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t - 1] for t in range(N_total - N_OOS, N_total)])
e_naive = y_true_ro - y_naive_ro
oos_dates = [dates.iloc[t] for t in range(N_total - N_OOS, N_total)]

# Chẩn đoán: lỗi tái tạo trend đơn thuần (cycle dự báo hoàn hảo = actual)
diag_trend_err = []
for j, t in enumerate(range(N_total - N_OOS, N_total)):
    df_cyc, trend_next = panels[t]
    actual_cycle_t = df_log[pc.TARGET].iloc[RAW_OFFSET + t] - trend_next
    recon_perfect = np.exp(trend_next + actual_cycle_t)   # = y_true (tautology check)
    # lỗi nếu cycle dự báo = cycle cuối cùng quan sát được (naive cycle)
    recon_naive_cycle = np.exp(trend_next + df_cyc[pc.TARGET].iloc[-1])
    diag_trend_err.append(y_true_ro[j] - recon_naive_cycle)
log(f"Chẩn đoán — RMSE(naive-cycle + realtime-trend): {np.sqrt(np.mean(np.array(diag_trend_err)**2)):.4f}"
    f" | RMSE(naive RW level): {np.sqrt(np.mean(e_naive**2)):.4f}")

# =====================================================================
# P3rt — CORE ABLATION rolling-origin real-time
# =====================================================================
log("P3rt: core ablation ...")
scen_list = ['baseline', 'chaos', 'warper', 'sync']
models_names = list(get_models().keys())
errors = {(s, m): [] for s in scen_list for m in models_names}
preds_store = {(s, m): [] for s in scen_list for m in models_names}

for j, t in enumerate(range(N_total - N_OOS, N_total)):
    df_cyc, trend_next = panels[t]
    # X_test: 1 dong — lags lay truc tiep tu duoi cung cua df_cyc (stitching voi 1 dong gia)
    df_te_placeholder = pd.DataFrame({c: [0.0] for c in df_cyc.columns})
    X_te, _ = pc.make_test_features(df_cyc, df_te_placeholder, lags_ro)
    for scen in scen_list:
        seed = pc.MASTER_SEED * 1000 + t
        Xtr, ytr = build_train_matrix(df_cyc, lags_ro, scen, 'strong', 1, seed)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(model.predict(X_te)[0] + trend_next))
            preds_store[(scen, mname)].append(yp)
            errors[(scen, mname)].append(y_true_ro[j] - yp)
    if (j + 1) % 12 == 0:
        log(f"   origin {j+1}/{N_OOS}")

# Benchmarks (giu nguyen tu v1: AO + ARIMA)
log("   benchmarks ...")
log_cpi = df_log[pc.TARGET]
best_order, best_bic = None, np.inf
for p_ in range(4):
    for q_ in range(4):
        try:
            r = sm.tsa.SARIMAX(log_cpi.iloc[:pre_raw_end], order=(p_, 1, q_), trend='c').fit(disp=False)
            if r.bic < best_bic:
                best_bic, best_order = r.bic, (p_, 1, q_)
        except Exception:
            pass
log(f"   ARIMA order: {best_order}")
ao_preds, arima_preds = [], []
for t in range(N_total - N_OOS, N_total):
    hist = log_cpi.iloc[:RAW_OFFSET + t]
    ao_preds.append(np.exp(hist.iloc[-1] + hist.diff().dropna().iloc[-12:].mean()))
    r = sm.tsa.SARIMAX(hist, order=best_order, trend='c').fit(disp=False)
    arima_preds.append(float(np.exp(r.forecast(1).iloc[0])))
e_ao = y_true_ro - np.array(ao_preds)
e_arima = y_true_ro - np.array(arima_preds)

rows = []
for (scen, mname), e in errors.items():
    e = np.array(e)
    m = pc.metrics(y_true_ro, y_true_ro - e, y_naive_ro)
    if scen != 'baseline':
        dm, pv = pc.dm_test_hln(e, np.array(errors[('baseline', mname)]))
    else:
        dm, pv = np.nan, np.nan
    dm_n, pv_n = pc.dm_test_hln(e, e_naive)
    rows.append(dict(Model=mname, Scenario=scen, **m, DM_vs_baseline=dm, p_vs_baseline=pv,
                     DM_vs_naive=dm_n, p_vs_naive=pv_n))
for nm, e_b in [('NaiveRW', e_naive), ('AtkesonOhanian', e_ao), ('ARIMA', e_arima)]:
    rows.append(dict(Model=nm, Scenario='benchmark', **pc.metrics(y_true_ro, y_true_ro - e_b, y_naive_ro),
                     DM_vs_baseline=np.nan, p_vs_baseline=np.nan, DM_vs_naive=np.nan, p_vs_naive=np.nan))
df_p3 = pd.DataFrame(rows)
df_p3.to_csv(f"{OUT}/P3rt_rolling_origin.csv", index=False)
pd.DataFrame({'date': oos_dates, 'y_true': y_true_ro,
              **{f"{s}|{m}": preds_store[(s, m)] for s, m in preds_store}}
             ).to_csv(f"{OUT}/P3rt_predictions.csv", index=False)
log("   P3rt xong:\n" + df_p3.round(4).to_string())

# =====================================================================
# P4rt — MODELING-SPACE: hamilton real-time vs loglevel vs dlog
# (loglevel/dlog lay tu run v1 — chi chay lai hamilton_rt o day)
# =====================================================================
rows = []
for mname in models_names:
    e = np.array(errors[('baseline', mname)])
    rows.append(dict(Space='hamilton_rt', Model=mname, **pc.metrics(y_true_ro, y_true_ro - e, y_naive_ro)))
df_p4rt = pd.DataFrame(rows)
df_p4rt.to_csv(f"{OUT}/P4rt_hamilton_realtime.csv", index=False)
log("P4rt (hamilton real-time baseline):\n" + df_p4rt.round(4).to_string())

# =====================================================================
# P5rt — SENSITIVITY grid real-time (LR + XGB)
# =====================================================================
log("P5rt: sensitivity ...")
rows = []
sens_models = ['LinearReg', 'XGBoost']
for scen in ['chaos', 'warper', 'sync']:
    for intensity in ['mild', 'strong']:
        for vol in [1, 3, 5]:
            errs = {m: [] for m in sens_models}
            for j, t in enumerate(range(N_total - N_OOS, N_total)):
                df_cyc, trend_next = panels[t]
                df_te_placeholder = pd.DataFrame({c: [0.0] for c in df_cyc.columns})
                X_te, _ = pc.make_test_features(df_cyc, df_te_placeholder, lags_ro)
                Xtr, ytr = build_train_matrix(df_cyc, lags_ro, scen, intensity, vol,
                                              pc.MASTER_SEED * 1000 + t)
                for mname in sens_models:
                    model = get_models()[mname]
                    model.fit(Xtr, ytr)
                    yp = float(np.exp(model.predict(X_te)[0] + trend_next))
                    errs[mname].append(y_true_ro[j] - yp)
            for mname, e in errs.items():
                e = np.array(e)
                dm, pv = pc.dm_test_hln(e, np.array(errors[('baseline', mname)]))
                rows.append(dict(Scenario=scen, Intensity=intensity, Volume=vol, Model=mname,
                                 **pc.metrics(y_true_ro, y_true_ro - e, y_naive_ro),
                                 DM_vs_baseline=dm, p_vs_baseline=pv))
            log(f"   {scen}/{intensity}/vol{vol} xong")
df_p5 = pd.DataFrame(rows)
df_p5.to_csv(f"{OUT}/P5rt_sensitivity.csv", index=False)
log("   P5rt xong:\n" + df_p5.round(4).to_string())
log(f"HOAN TAT v2. Ket qua: {OUT}/P3rt_*, P4rt_*, P5rt_*")
