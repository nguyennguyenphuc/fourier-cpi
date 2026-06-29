# -*- coding: utf-8 -*-
"""
Phase A runner — thực thi toàn bộ thực nghiệm và lưu kết quả vào phase_a/results/.

Các khối:
  P1  Load + Hamilton decompose + stationarity benchmark (Bước 1-2)
  P2  Fixed-window (12 tháng cuối) — tái lập v1 + Time-Warper + multi-seed
  P3  Rolling-origin one-step-ahead (60 origins) + DM/HLN + benchmarks
  P4  Modeling-space ablation: log-level / dlog / hamilton (baseline, rolling-origin)
  P5  Sensitivity: scenario x intensity x volume (rolling-origin, LR+XGB)
  P6  A9 cross-correlation preservation check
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

N_OOS = 60          # rolling-origin: 60 tháng cuối (4/2021 - 3/2026)
N_SEEDS = 10        # multi-seed cho fixed-window
TEST_SIZE = 12

def get_models():
    return {
        'LinearReg': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
    }

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

# =====================================================================
# P1 — LOAD + DECOMPOSE + STATIONARITY
# =====================================================================
log("P1: load + Hamilton filter ...")
D = pc.load_and_decompose(CSV)
df_stat, trends, dates = D['df_stationary'], D['trends'], D['dates_valid']
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(df_stat)
log(f"   df_stationary: {df_stat.shape}, dates {dates.iloc[0].date()} -> {dates.iloc[-1].date()}")

rep = pc.stationarity_battery(df_stat)
rep.to_csv(f"{OUT}/P1_stationarity_benchmark.csv")
log(f"   stationarity benchmark: consensus>=3: {(rep['consensus']>=3).sum()}/13, audit_pass={pc.audit_pass(rep)}")

# Số dòng raw bị Hamilton filter cắt (để map index stationary -> raw)
RAW_OFFSET = len(df_log) - N_total

# =====================================================================
# Helpers dùng chung
# =====================================================================
def trend_extrapolate(trend_series, n_ahead, lookback=30):
    last = trend_series.iloc[-lookback:].values
    x = np.arange(lookback).reshape(-1, 1)
    lr = LinearRegression().fit(x, last)
    xf = np.arange(lookback, lookback + n_ahead).reshape(-1, 1)
    return lr.predict(xf)

def reconstruct_level(y_pred_cycle, trend_fc):
    return np.exp(np.asarray(y_pred_cycle) + np.asarray(trend_fc))

def build_train_matrix(df_train_stat, lags, scenario, intensity, n_copies, seed):
    """X_train/y_train: gốc + n_copies bản augmented (mỗi bản 1 draw mới)."""
    X0, y0 = pc.make_features(df_train_stat, lags)
    if scenario == 'baseline' or n_copies == 0:
        return X0, y0
    core = list(lags.keys())
    Xs, ys = [X0], [y0]
    rng = np.random.default_rng(seed)
    for _ in range(n_copies):
        df_aug = pc.augment(df_train_stat[core], scenario, intensity=intensity, rng=rng)
        Xa, ya = pc.make_features(df_aug, lags)
        Xs.append(Xa); ys.append(ya)
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)

# =====================================================================
# P2 — FIXED WINDOW (tái lập v1 + Time-Warper + multi-seed)
# =====================================================================
log("P2: fixed-window 12 thang cuoi, multi-seed ...")
df_train_fw = df_stat.iloc[:-TEST_SIZE]
df_test_fw = df_stat.iloc[-TEST_SIZE:]
trends_train_fw = trends.iloc[:-TEST_SIZE]

cand_fw = pc.candidate_lags(df_train_fw)
lags_fw = pc.sbic_stepwise(df_train_fw, cand_fw)
log(f"   lags (fixed-window train): {lags_fw}")
json.dump(lags_fw, open(f"{OUT}/P2_lags_fixed_window.json", 'w'))

X_test_fw, _ = pc.make_test_features(df_train_fw, df_test_fw, lags_fw)
y_true_fw = df_raw[pc.TARGET].iloc[-TEST_SIZE:].values
trend_fc_fw = trend_extrapolate(trends_train_fw[pc.TARGET], TEST_SIZE)
y_naive_fw = df_raw[pc.TARGET].iloc[-TEST_SIZE-1:-1].values  # RW: gia tri thang truoc

rows_p2 = []
for scen in ['baseline', 'chaos', 'warper', 'sync']:
    seeds = [pc.MASTER_SEED] if scen == 'baseline' else [pc.MASTER_SEED + k for k in range(N_SEEDS)]
    for seed in seeds:
        Xtr, ytr = build_train_matrix(df_train_fw, lags_fw, scen, 'strong', 1, seed)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            y_pred = reconstruct_level(model.predict(X_test_fw), trend_fc_fw)
            m = pc.metrics(y_true_fw, y_pred, y_naive_fw)
            rows_p2.append(dict(Model=mname, Scenario=scen, Seed=seed, **m))
df_p2 = pd.DataFrame(rows_p2)
df_p2.to_csv(f"{OUT}/P2_fixed_window_all.csv", index=False)
agg = df_p2.groupby(['Model', 'Scenario']).agg(
    RMSE_mean=('RMSE', 'mean'), RMSE_std=('RMSE', 'std'),
    MAE_mean=('MAE', 'mean'), MAPE_mean=('MAPE', 'mean'), U2_mean=('TheilU2', 'mean'))
agg.to_csv(f"{OUT}/P2_fixed_window_agg.csv")
log("   P2 xong:\n" + agg.round(4).to_string())

# =====================================================================
# P3 — ROLLING-ORIGIN ONE-STEP-AHEAD (60 origins)
# =====================================================================
log("P3: rolling-origin (60 origins) ...")
# Chon lags tren du lieu PRE-OOS de tranh lookahead
df_pre_oos = df_stat.iloc[:N_total - N_OOS]
cand_ro = pc.candidate_lags(df_pre_oos)
lags_ro = pc.sbic_stepwise(df_pre_oos, cand_ro)
log(f"   lags (pre-OOS): {lags_ro}")
json.dump(lags_ro, open(f"{OUT}/P3_lags_pre_oos.json", 'w'))

scen_list = ['baseline', 'chaos', 'warper', 'sync']
models_proto = get_models()
errors = {(s, m): [] for s in scen_list for m in models_proto}
preds_store = {(s, m): [] for s in scen_list for m in models_proto}
y_true_ro, y_naive_ro, oos_dates = [], [], []

for j, t in enumerate(range(N_total - N_OOS, N_total)):
    # train: du lieu stationary den t-1 ; predict thang t
    df_tr = df_stat.iloc[:t]
    df_te = df_stat.iloc[t:t + 1]
    X_te, _ = pc.make_test_features(df_tr, df_te, lags_ro)
    tr_fc = trend_extrapolate(trends.iloc[:t][pc.TARGET], 1)
    y_t = df_raw[pc.TARGET].iloc[RAW_OFFSET + t]
    y_nv = df_raw[pc.TARGET].iloc[RAW_OFFSET + t - 1]
    y_true_ro.append(y_t); y_naive_ro.append(y_nv); oos_dates.append(dates.iloc[t])

    for scen in scen_list:
        seed = pc.MASTER_SEED * 1000 + t  # seed phu thuoc origin -> reproducible
        Xtr, ytr = build_train_matrix(df_tr, lags_ro, scen, 'strong', 1, seed)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = reconstruct_level(model.predict(X_te), tr_fc)[0]
            preds_store[(scen, mname)].append(yp)
            errors[(scen, mname)].append(y_t - yp)
    if (j + 1) % 12 == 0:
        log(f"   origin {j+1}/{N_OOS}")

y_true_ro = np.array(y_true_ro); y_naive_ro = np.array(y_naive_ro)

# Benchmarks: Naive RW, Atkeson-Ohanian, ARIMA tren log-level
log("   benchmarks AO + ARIMA ...")
e_naive = y_true_ro - y_naive_ro
ao_preds, arima_preds = [], []
log_cpi_full = df_log[pc.TARGET]
# chon bac ARIMA tren pre-OOS bang BIC (grid nho, d=1)
best_order, best_bic = None, np.inf
pre_end_raw = RAW_OFFSET + N_total - N_OOS
for p_ in range(4):
    for q_ in range(4):
        try:
            r = sm.tsa.SARIMAX(log_cpi_full.iloc[:pre_end_raw], order=(p_, 1, q_),
                               trend='c').fit(disp=False)
            if r.bic < best_bic:
                best_bic, best_order = r.bic, (p_, 1, q_)
        except Exception:
            pass
log(f"   ARIMA order (BIC, pre-OOS): {best_order}")
for t in range(N_total - N_OOS, N_total):
    raw_t = RAW_OFFSET + t
    hist = log_cpi_full.iloc[:raw_t]
    # AO: trung binh dlog 12 thang gan nhat
    dl = hist.diff().dropna()
    ao_preds.append(np.exp(hist.iloc[-1] + dl.iloc[-12:].mean()))
    try:
        r = sm.tsa.SARIMAX(hist, order=best_order, trend='c').fit(disp=False)
        arima_preds.append(float(np.exp(r.forecast(1).iloc[0])))
    except Exception:
        arima_preds.append(np.nan)
ao_preds = np.array(ao_preds); arima_preds = np.array(arima_preds)
e_ao = y_true_ro - ao_preds; e_arima = y_true_ro - arima_preds

rows_p3 = []
for (scen, mname), e in errors.items():
    e = np.array(e)
    m = pc.metrics(y_true_ro, y_true_ro - e, y_naive_ro)
    # DM vs baseline cung model
    e_base = np.array(errors[('baseline', mname)])
    if scen != 'baseline':
        dm, pv = pc.dm_test_hln(e, e_base)  # DM<0: scen tot hon baseline
    else:
        dm, pv = np.nan, np.nan
    dm_n, pv_n = pc.dm_test_hln(e, e_naive)
    rows_p3.append(dict(Model=mname, Scenario=scen, **m,
                        DM_vs_baseline=dm, p_vs_baseline=pv,
                        DM_vs_naive=dm_n, p_vs_naive=pv_n))
for nm, e_b in [('NaiveRW', e_naive), ('AtkesonOhanian', e_ao), ('ARIMA', e_arima)]:
    m = pc.metrics(y_true_ro, y_true_ro - e_b, y_naive_ro)
    rows_p3.append(dict(Model=nm, Scenario='benchmark', **m,
                        DM_vs_baseline=np.nan, p_vs_baseline=np.nan,
                        DM_vs_naive=np.nan, p_vs_naive=np.nan))
df_p3 = pd.DataFrame(rows_p3)
df_p3.to_csv(f"{OUT}/P3_rolling_origin.csv", index=False)
pd.DataFrame({'date': oos_dates, 'y_true': y_true_ro,
              **{f"{s}|{m}": preds_store[(s, m)] for s, m in preds_store}}
             ).to_csv(f"{OUT}/P3_predictions.csv", index=False)
log("   P3 xong:\n" + df_p3.round(4).to_string())

# =====================================================================
# P4 — MODELING-SPACE ABLATION (baseline-only, rolling-origin)
# =====================================================================
log("P4: modeling-space ablation ...")
df_loglevel = df_log.iloc[RAW_OFFSET:].reset_index(drop=True)   # cung do dai voi df_stat
df_dlog = df_log.diff().iloc[RAW_OFFSET:].reset_index(drop=True)

def space_eval(space):
    if space == 'hamilton':
        df_sp = df_stat
    elif space == 'loglevel':
        df_sp = df_loglevel
    elif space == 'dlog':
        df_sp = df_dlog
    pre = df_sp.iloc[:N_total - N_OOS]
    lags_sp = pc.sbic_stepwise(pre, pc.candidate_lags(pre))
    errs = {m: [] for m in models_proto}
    for t in range(N_total - N_OOS, N_total):
        df_tr, df_te = df_sp.iloc[:t], df_sp.iloc[t:t + 1]
        X_te, _ = pc.make_test_features(df_tr, df_te, lags_sp)
        Xtr, ytr = pc.make_features(df_tr, lags_sp)
        y_t = df_raw[pc.TARGET].iloc[RAW_OFFSET + t]
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            raw_pred = model.predict(X_te)[0]
            if space == 'hamilton':
                yp = np.exp(raw_pred + trend_extrapolate(trends.iloc[:t][pc.TARGET], 1)[0])
            elif space == 'loglevel':
                yp = np.exp(raw_pred)
            elif space == 'dlog':
                yp = np.exp(df_log[pc.TARGET].iloc[RAW_OFFSET + t - 1] + raw_pred)
            errs[mname].append(y_t - yp)
    return lags_sp, errs

rows_p4 = []
for space in ['hamilton', 'loglevel', 'dlog']:
    lags_sp, errs = space_eval(space)
    for mname, e in errs.items():
        m = pc.metrics(y_true_ro, y_true_ro - np.array(e), y_naive_ro)
        rows_p4.append(dict(Space=space, Model=mname, **m))
    log(f"   {space}: lags={lags_sp}")
df_p4 = pd.DataFrame(rows_p4)
df_p4.to_csv(f"{OUT}/P4_modeling_space.csv", index=False)
log("   P4 xong:\n" + df_p4.round(4).to_string())

# =====================================================================
# P5 — SENSITIVITY: scenario x intensity x volume (LR + XGB)
# =====================================================================
log("P5: sensitivity grid ...")
rows_p5 = []
sens_models = {k: v for k, v in get_models().items() if k in ['LinearReg', 'XGBoost']}
for scen in ['chaos', 'warper', 'sync']:
    for intensity in ['mild', 'strong']:
        for vol in [1, 3, 5]:
            errs = {m: [] for m in sens_models}
            for t in range(N_total - N_OOS, N_total):
                df_tr = df_stat.iloc[:t]
                df_te = df_stat.iloc[t:t + 1]
                X_te, _ = pc.make_test_features(df_tr, df_te, lags_ro)
                tr_fc = trend_extrapolate(trends.iloc[:t][pc.TARGET], 1)
                y_t = df_raw[pc.TARGET].iloc[RAW_OFFSET + t]
                seed = pc.MASTER_SEED * 1000 + t
                Xtr, ytr = build_train_matrix(df_tr, lags_ro, scen, intensity, vol, seed)
                for mname in sens_models:
                    model = get_models()[mname]
                    model.fit(Xtr, ytr)
                    yp = reconstruct_level(model.predict(X_te), tr_fc)[0]
                    errs[mname].append(y_t - yp)
            for mname, e in errs.items():
                e = np.array(e)
                m = pc.metrics(y_true_ro, y_true_ro - e, y_naive_ro)
                e_base = np.array(errors[('baseline', mname)])
                dm, pv = pc.dm_test_hln(e, e_base)
                rows_p5.append(dict(Scenario=scen, Intensity=intensity, Volume=vol,
                                    Model=mname, **m, DM_vs_baseline=dm, p_vs_baseline=pv))
            log(f"   {scen}/{intensity}/vol{vol} xong")
df_p5 = pd.DataFrame(rows_p5)
df_p5.to_csv(f"{OUT}/P5_sensitivity.csv", index=False)
log("   P5 xong:\n" + df_p5.round(4).to_string())

# =====================================================================
# P6 — A9: CROSS-CORRELATION PRESERVATION (Synchronizer)
# =====================================================================
log("P6: cross-correlation preservation check ...")
core = list(lags_ro.keys())
rows_p6 = []
rng6 = np.random.default_rng(pc.MASTER_SEED)
for scen in ['sync', 'chaos', 'warper']:
    df_aug = pc.augment(df_pre_oos[core], scen, intensity='strong', rng=rng6)
    mx, mn = pc.cross_corr_preservation(df_pre_oos[core], df_aug)
    rows_p6.append(dict(Scenario=scen, max_abs_dev=mx, mean_abs_dev=mn))
df_p6 = pd.DataFrame(rows_p6)
df_p6.to_csv(f"{OUT}/P6_crosscorr_preservation.csv", index=False)
log("   P6 xong:\n" + df_p6.round(4).to_string())

# Stationarity audit cho cac scenario (strong, 1 copy)
log("P6b: stationarity audit cho augmented data ...")
rows_p6b = []
rng6b = np.random.default_rng(pc.MASTER_SEED + 7)
for scen in ['chaos', 'warper', 'sync']:
    df_aug = pc.augment(df_pre_oos[core], scen, intensity='strong', rng=rng6b)
    r = pc.stationarity_battery(df_aug)
    r['Scenario'] = scen
    rows_p6b.append(r.reset_index())
    log(f"   {scen}: audit_pass={pc.audit_pass(r)}")
pd.concat(rows_p6b).to_csv(f"{OUT}/P6b_stationarity_augmented.csv", index=False)

log(f"HOAN TAT. Ket qua trong {OUT}/")
