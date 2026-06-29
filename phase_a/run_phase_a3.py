# -*- coding: utf-8 -*-
"""
Phase A runner v3 — hai thực nghiệm mở rộng quyết định:

E1 (h=1, Δlog space): Fourier augmentation ablation trong không gian sai phân
   — nơi pipeline cạnh tranh được với AO/ARIMA. Trả lời: "augmentation có giúp
   ở không gian mô hình hóa TỐT NHẤT không?"

E2 (h=6, Hamilton filter-horizon-matched): trend_{t+6} = f(y_t..y_{t-3}) quan sát
   được đầy đủ tại thời điểm dự báo -> không extrapolate, không leakage.
   Đây là cách dùng Hamilton filter ĐÚNG THIẾT KẾ cho dự báo.
   Benchmarks h=6: NaiveRW6 (y_{t+6}=y_t), AO6, ARIMA6, Δlog-direct h=6.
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
N_OOS = 60
H_FC = 6   # horizon khop voi h cua Hamilton filter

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
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total
dates = D['dates_valid']
oos_range = list(range(N_total - N_OOS, N_total))
y_true = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t] for t in oos_range])
y_naive1 = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t - 1] for t in oos_range])
y_naive6 = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t - H_FC] for t in oos_range])

def min_lag_filter(cands, min_lag):
    out = {}
    for v, lags in cands.items():
        keep = [l for l in lags if l >= min_lag]
        if keep:
            out[v] = keep
    return out

def candidate_lags_minlag(df_train, min_lag=1, max_lags=24, top_k=3):
    c = pc.candidate_lags(df_train, max_lags=max_lags, top_k=top_k)
    c = min_lag_filter(c, min_lag)
    if pc.TARGET not in c:
        c[pc.TARGET] = [min_lag]
    return c

def build_train_matrix(df_panel, lags, scenario, intensity, n_copies, seed, core_cols):
    X0, y0 = pc.make_features(df_panel, lags)
    if scenario == 'baseline' or n_copies == 0:
        return X0, y0
    Xs, ys = [X0], [y0]
    rng = np.random.default_rng(seed)
    for _ in range(n_copies):
        df_aug = pc.augment(df_panel[core_cols], scenario, intensity=intensity, rng=rng)
        Xa, ya = pc.make_features(df_aug, lags)
        Xs.append(Xa); ys.append(ya)
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)

def eval_block(errors_dict, e_naive, label, benchmarks=None):
    rows = []
    for (scen, mname), e in errors_dict.items():
        e = np.array(e)
        m = pc.metrics(y_true, y_true - e, y_true - e_naive)
        if scen != 'baseline':
            dm, pv = pc.dm_test_hln(e, np.array(errors_dict[('baseline', mname)]))
        else:
            dm, pv = np.nan, np.nan
        dm_n, pv_n = pc.dm_test_hln(e, e_naive)
        rows.append(dict(Eval=label, Model=mname, Scenario=scen, **m,
                         DM_vs_baseline=dm, p_vs_baseline=pv, DM_vs_naive=dm_n, p_vs_naive=pv_n))
    if benchmarks:
        for nm, e_b in benchmarks.items():
            rows.append(dict(Eval=label, Model=nm, Scenario='benchmark',
                             **pc.metrics(y_true, y_true - np.asarray(e_b), y_true - e_naive),
                             DM_vs_baseline=np.nan, p_vs_baseline=np.nan,
                             DM_vs_naive=np.nan, p_vs_naive=np.nan))
    return pd.DataFrame(rows)

# =====================================================================
# E1 — h=1, KHÔNG GIAN Δlog + AUGMENTATION
# =====================================================================
log("E1: dlog space + augmentation (h=1) ...")
df_dlog_full = df_log.diff()
# panel dùng cho origin t: dlog đến raw index (RAW_OFFSET+t-1)
pre = df_dlog_full.iloc[1:RAW_OFFSET + N_total - N_OOS].reset_index(drop=True)
lags_e1 = pc.sbic_stepwise(pre, candidate_lags_minlag(pre, min_lag=1))
core_e1 = sorted(set(list(lags_e1.keys()) + [pc.TARGET]))
log(f"   lags E1 (dlog, pre-OOS): {lags_e1}")
json.dump(lags_e1, open(f"{OUT}/E1_lags.json", 'w'))

scen_list = ['baseline', 'chaos', 'warper', 'sync']
models_names = list(get_models().keys())
err_e1 = {(s, m): [] for s in scen_list for m in models_names}
for j, t in enumerate(oos_range):
    raw_t = RAW_OFFSET + t
    panel = df_dlog_full.iloc[1:raw_t].reset_index(drop=True)   # den t-1
    placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
    X_te, _ = pc.make_test_features(panel, placeholder, lags_e1)
    anchor = df_log[pc.TARGET].iloc[raw_t - 1]
    for scen in scen_list:
        Xtr, ytr = build_train_matrix(panel, lags_e1, scen, 'strong', 1,
                                      pc.MASTER_SEED * 1000 + t, core_e1)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(anchor + model.predict(X_te)[0]))
            err_e1[(scen, mname)].append(y_true[j] - yp)
    if (j + 1) % 20 == 0:
        log(f"   origin {j+1}/{N_OOS}")
df_e1 = eval_block(err_e1, y_true - y_naive1, 'E1_dlog_h1')
df_e1.to_csv(f"{OUT}/E1_dlog_augmentation.csv", index=False)
log("   E1 xong:\n" + df_e1.round(4).to_string())

# =====================================================================
# E2 — h=6 DIRECT, HAMILTON FILTER-HORIZON-MATCHED
# =====================================================================
log("E2: h=6 direct, filter-horizon-matched ...")
# Lag selection: cycle panel pre-OOS, candidate lags >= 6 (thong tin den t-6)
hist_pre = df_log.iloc[:RAW_OFFSET + N_total - N_OOS - H_FC + 1]
cyc_pre, _ = pc.realtime_stationary_panel(hist_pre, list(df_log.columns))
lags_e2 = pc.sbic_stepwise(cyc_pre, candidate_lags_minlag(cyc_pre, min_lag=H_FC))
# Target luon phai co mat trong panel augment (du SBIC co chon lag cua no hay khong)
core_e2 = sorted(set(list(lags_e2.keys()) + [pc.TARGET]))
log(f"   lags E2 (cycle, >=6): {lags_e2}")
json.dump(lags_e2, open(f"{OUT}/E2_lags.json", 'w'))

err_e2 = {(s, m): [] for s in scen_list for m in models_names}
preds_e2 = {(s, m): [] for s in scen_list for m in models_names}
for j, t in enumerate(oos_range):
    raw_t = RAW_OFFSET + t
    # Thong tin den thoi diem (t - 6). Hamilton fit tren hist; trend cho t tinh truc tiep.
    hist = df_log.iloc[:raw_t - H_FC + 1]            # den t-6 (inclusive)
    cyc_panel = {}
    trend_t = None
    for c in sorted(set(core_e2 + [pc.TARGET])):
        cycle, beta, _ = pc.hamilton_realtime(hist[c].values)
        cyc_panel[c] = cycle
        if c == pc.TARGET:
            y_ = hist[pc.TARGET].values
            T_ = len(y_)
            # trend_{t} voi t = T_-1+H_FC: regressors y[t-6-i] = y[T_-1-i], i=0..3 — quan sat duoc
            x_t = np.concatenate([[1.0], [y_[T_ - 1 - i] for i in range(pc.P_HAMILTON)]])
            trend_t = float(x_t @ beta)
    cyc_panel = pd.DataFrame(cyc_panel)
    # X_test: du bao cycle_t tu cac lag >= 6 (lag 6 = cycle tai t-6 = dong cuoi panel)
    placeholder = pd.DataFrame({c: [0.0] for c in cyc_panel.columns})
    stitch = pd.concat([cyc_panel] + [placeholder] * H_FC, ignore_index=True)
    Xf, _ = pc.make_features(stitch, lags_e2)
    X_te = Xf.iloc[[-1]]
    for scen in scen_list:
        Xtr, ytr = build_train_matrix(cyc_panel, lags_e2, scen, 'strong', 1,
                                      pc.MASTER_SEED * 1000 + t, core_e2)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(model.predict(X_te)[0] + trend_t))
            preds_e2[(scen, mname)].append(yp)
            err_e2[(scen, mname)].append(y_true[j] - yp)
    if (j + 1) % 12 == 0:
        log(f"   origin {j+1}/{N_OOS}")

# Benchmarks h=6
log("   benchmarks h=6 ...")
log_cpi = df_log[pc.TARGET]
best_order, best_bic = None, np.inf
for p_ in range(4):
    for q_ in range(4):
        try:
            r = sm.tsa.SARIMAX(log_cpi.iloc[:RAW_OFFSET + N_total - N_OOS], order=(p_, 1, q_),
                               trend='c').fit(disp=False)
            if r.bic < best_bic:
                best_bic, best_order = r.bic, (p_, 1, q_)
        except Exception:
            pass
ao6, arima6 = [], []
for t in oos_range:
    hist = log_cpi.iloc[:RAW_OFFSET + t - H_FC + 1]
    dl = hist.diff().dropna()
    ao6.append(np.exp(hist.iloc[-1] + H_FC * dl.iloc[-12:].mean()))
    r = sm.tsa.SARIMAX(hist, order=best_order, trend='c').fit(disp=False)
    arima6.append(float(np.exp(r.forecast(H_FC).iloc[-1])))

# Δlog-direct h=6: target = log y_t - log y_{t-6}, features dlog lags >= 6
pre6 = df_dlog_full.iloc[1:RAW_OFFSET + N_total - N_OOS - H_FC + 1].reset_index(drop=True)
target6 = (df_log[pc.TARGET] - df_log[pc.TARGET].shift(H_FC))
lags_e2d = pc.sbic_stepwise(pre6, candidate_lags_minlag(pre6, min_lag=H_FC))
log(f"   lags dlog-direct h=6: {lags_e2d}")
err_e2d = {m: [] for m in models_names}
for j, t in enumerate(oos_range):
    raw_t = RAW_OFFSET + t
    hist_dlog = df_dlog_full.iloc[1:raw_t - H_FC + 1].reset_index(drop=True)
    # target: 6-month log change ket thuc tai cac thoi diem trong qua khu
    # build training: voi moi tau, y = log y_tau - log y_{tau-6}; X = dlog lags >= 6 truoc do
    df_t6 = hist_dlog.copy()
    # cumulative 6-month change: rolling sum cua dlog
    y6 = df_dlog_full[pc.TARGET].rolling(H_FC).sum()
    # align: hist_dlog index 0 ~ raw index 1
    y6_hist = y6.iloc[1:raw_t - H_FC + 1].reset_index(drop=True)
    feat = pd.DataFrame(index=df_t6.index)
    for var, lags in lags_e2d.items():
        for lag in lags:
            feat[f"{var}_lag{lag}"] = df_t6[var].shift(lag - H_FC)  # lag tinh tu thoi diem t (target)
    # target tai thoi diem tau = y6 shifted: y6_hist da la 6m-change ket thuc tai tau
    data = pd.concat([y6_hist.rename('Target'), feat], axis=1).dropna()
    Xtr, ytr = data.drop(columns=['Target']), data['Target']
    x_last = {f"{var}_lag{lag}": df_t6[var].iloc[-(lag - H_FC) - 1] if lag > H_FC else df_t6[var].iloc[-1]
              for var, lags in lags_e2d.items() for lag in lags}
    X_te = pd.DataFrame([x_last])[Xtr.columns]
    anchor6 = df_log[pc.TARGET].iloc[raw_t - H_FC]
    for mname, model in get_models().items():
        model.fit(Xtr, ytr)
        yp = float(np.exp(anchor6 + model.predict(X_te)[0]))
        err_e2d[mname].append(y_true[j] - yp)

bench6 = {'NaiveRW6': y_true - y_naive6, 'AO6': y_true - np.array(ao6), 'ARIMA6': y_true - np.array(arima6)}
for mname, e in err_e2d.items():
    bench6[f'dlogDirect6_{mname}'] = np.array(e)
df_e2 = eval_block(err_e2, y_true - y_naive6, 'E2_hamilton_h6', benchmarks=bench6)
df_e2.to_csv(f"{OUT}/E2_h6_filter_matched.csv", index=False)
pd.DataFrame({'date': [dates.iloc[t] for t in oos_range], 'y_true': y_true,
              **{f"{s}|{m}": preds_e2[(s, m)] for s, m in preds_e2}}
             ).to_csv(f"{OUT}/E2_predictions.csv", index=False)
log("   E2 xong:\n" + df_e2.round(4).to_string())
log("HOAN TAT v3.")
