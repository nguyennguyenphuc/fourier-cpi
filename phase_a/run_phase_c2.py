# -*- coding: utf-8 -*-
"""
C2 — HYBRID (Zhang 2003 two-stage): ARIMA bat phan tuyen tinh, ML hoc residual.
Per origin t: SARIMAX(2,1,3) fit tren log-CPI den t-1 -> innovations (one-step
in-sample residuals) + forecast; ML du bao residual ke tiep tu dlog panel features.
Augmentation: residual duoc ghep vao panel nhu cot thu 14 va augment JOINT (sync),
nen moi synthetic row co ca features lan target nhat quan.
final = exp(arima_forecast_log + resid_pred).
Outputs: results/C2_hybrid.csv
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

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
CSV = os.path.join(HERE, '..', 'CPI_Features_data_Final.csv')
N_OOS, NCOPIES, R_STREAMS = 60, 5, 10
RESID = '_ARIMA_RESID'

t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

def get_models():
    return {
        'LinearReg': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
    }
MODELS = list(get_models().keys())

log("Load + ARIMA per-origin (fit 1 lan/origin, cache residuals) ...")
D = pc.load_and_decompose(CSV)
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total
oos_range = list(range(N_total - N_OOS, N_total))
log_cpi = df_log[pc.TARGET]
df_dlog_full = df_log.diff()
y_true = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t] for t in oos_range])
y_naive = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t - 1] for t in oos_range])

arima_fc_log, resid_series = [], []   # per origin: forecast(log) + innovations series
for t in oos_range:
    hist = log_cpi.iloc[:RAW_OFFSET + t]
    r = sm.tsa.SARIMAX(hist, order=(2, 1, 3), trend='c').fit(disp=False)
    arima_fc_log.append(float(r.forecast(1).iloc[0]))
    res = pd.Series(np.asarray(r.resid), index=hist.index)
    res.iloc[:10] = 0.0   # burn-in dau chuoi
    resid_series.append(res)
arima_level = np.exp(np.array(arima_fc_log))
e_arima = y_true - arima_level
log(f"   ARIMA RMSE: {np.sqrt(np.mean(e_arima**2)):.4f}")

# Gate chan doan (DR4/Khashei-Bijari): residual ARIMA co trang (white) khong?
# Ljung-Box tren residuals cua fit cuoi cung (lags 12, 24)
from statsmodels.stats.diagnostic import acorr_ljungbox
lb = acorr_ljungbox(resid_series[-1].iloc[10:], lags=[12, 24], return_df=True)
log(f"   Ljung-Box residual ARIMA (origin cuoi): p(12)={lb.lb_pvalue.iloc[0]:.4f}, "
    f"p(24)={lb.lb_pvalue.iloc[1]:.4f}  (p lon => residual trang => kho co gi de ML hoc)")

lags_e1 = json.load(open(f"{OUT}/E1_lags.json"))
core_e1 = sorted(set(list(lags_e1.keys()) + [pc.TARGET]))
# Lag dict cho viec du bao residual: residual_t phu thuoc lags cua dlog panel
# (dung cung lag set E1) + lags cua chinh residual (1, 12)
lags_resid = dict(lags_e1)
lags_resid[RESID] = [1, 12]
core_resid = sorted(set(core_e1 + [RESID]))

def rmse(p): return float(np.sqrt(np.mean((y_true - np.asarray(p)) ** 2)))

rows = []
for window in [120, None]:
    wname = window or 'full'
    for aug in ['noaug', 'sync']:
        streams = range(R_STREAMS) if aug == 'sync' else [0]
        combo_preds_streams = {m: [] for m in MODELS}
        r2_acc = {m: [] for m in MODELS}
        for stream in streams:
            preds = {m: [] for m in MODELS}
            resid_pred_sq = {m: 0.0 for m in MODELS}
            resid_sq = 0.0
            for j, t in enumerate(oos_range):
                raw_t = RAW_OFFSET + t
                lo = 1 if window is None else max(1, raw_t - window)
                panel = df_dlog_full.iloc[lo:raw_t].copy()
                res = resid_series[j]
                # ghep residual (align theo index raw) lam cot target
                panel[RESID] = res.reindex(panel.index).fillna(0.0).values
                panel = panel.reset_index(drop=True)
                placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
                X_te, _ = pc.make_test_features(panel, lags_resid, target=RESID) if False else (None, None)
                # build test row: stitching voi placeholder
                stitch = pd.concat([panel, placeholder], ignore_index=True)
                Xf, _ = pc.make_features(stitch, lags_resid, target=RESID)
                X_te = Xf.iloc[[-1]]
                X0, y0 = pc.make_features(panel, lags_resid, target=RESID)
                if aug == 'sync':
                    rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t + stream * 1_000_000)
                    Xs, ys = [X0], [y0]
                    for _ in range(NCOPIES):
                        df_aug = pc.augment_flex(panel[core_resid], 'sync', intensity='mild', rng=rng)
                        Xa, ya = pc.make_features(df_aug, lags_resid, target=RESID)
                        Xs.append(Xa); ys.append(ya)
                    Xtr, ytr = pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)
                else:
                    Xtr, ytr = X0, y0
                # true next-residual (chi de tinh OOS R2): y_log_t - arima_fc_log
                true_resid = float(np.log(y_true[j]) - arima_fc_log[j])
                resid_sq += true_resid ** 2
                for mname in MODELS:
                    model = get_models()[mname]
                    model.fit(Xtr, ytr)
                    rp = float(model.predict(X_te)[0])
                    resid_pred_sq[mname] += (true_resid - rp) ** 2
                    preds[mname].append(float(np.exp(arima_fc_log[j] + rp)))
            for mname in MODELS:
                combo_preds_streams[mname].append(preds[mname])
                r2_acc[mname].append(1 - resid_pred_sq[mname] / resid_sq)
        for mname in MODELS:
            avg = np.mean(combo_preds_streams[mname], axis=0)
            e_h = y_true - avg
            dm, p = pc.dm_test_hln(e_h, e_arima)
            cw, p_cw = pc.clark_west(e_arima, e_h, arima_level, avg)
            rows.append(dict(Window=wname, Aug=aug, Model=mname, RMSE_hybrid=rmse(avg),
                             RMSE_ARIMA=np.sqrt(np.mean(e_arima**2)),
                             OOS_R2_resid=float(np.mean(r2_acc[mname])),
                             DM_vs_ARIMA=dm, p_vs_ARIMA=p, CW=cw, p_CW=p_cw))
        log(f"   window={wname} aug={aug} xong")
df_c2 = pd.DataFrame(rows)
df_c2.to_csv(f"{OUT}/C2_hybrid.csv", index=False)
log("C2:\n" + df_c2.round(4).to_string(index=False))
log("C2 HOAN TAT.")
