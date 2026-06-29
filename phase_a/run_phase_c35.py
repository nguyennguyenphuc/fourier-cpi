# -*- coding: utf-8 -*-
"""
C3xC5 — MAT TRAN CHINH: FRED-MD day du (126 vars) + direct multi-horizon h∈{3,6,12}.
Thiet ke "Medeiros-lite" theo DR1:
  - tcode transforms chuan McCracken-Ng; panel can bang (drop 5 cot thua NaN)
  - Per origin (REAL-TIME, guard PCA leakage — bug ma replication Naghi phai sua):
    standardize + PCA 8 factors fit CHI tren data <= t
  - Features: factors lags 0..3 (32) + pi (Δlog CPI) lags 0..3 (4)
  - Target: accumulated h-month log change  y_t^{(h)} = log P_{t+h} - log P_t
  - Arms: factors-{LR,RF,XGB} noaug + sync-augmented (8 streams, mild, 5 copies)
          + RidgeFull (121 vars x 4 lags, alpha=10, khong aug — proxy RR cua Medeiros)
  - Benchmarks: Naive-h, AO-h, ARIMA(2,1,3)-h (refit/origin), LocalLevel-h (UCSV-proxy)
  - DM-HLN (truncation h) vs ARIMA-h; CW vs noaug cho aug arms
OOS: 60 target-months cuoi cua FRED-MD (10/2020 - 9/2025).
Output: results/C35_multihorizon.csv
"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
FRED = os.path.join(HERE, '..', 'data', 'fredmd_full.csv')
N_OOS, N_FACT, NLAGS, NCOPIES, R_STREAMS = 60, 8, 4, 5, 8
HORIZONS = [3, 6, 12]
DROP_COLS = ['ACOGNO', 'ANDENOx', 'TWEXAFEGSMTHx', 'UMCSENTx', 'VIXCLSx']

t0 = time.time()
def log(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)

# ---------------- Load + tcode transforms ----------------
raw = pd.read_csv(FRED)
tcodes = raw.iloc[0].drop('sasdate').astype(float)
data = raw.iloc[1:].reset_index(drop=True)
dates = pd.to_datetime(data['sasdate'])
data = data.drop(columns=['sasdate']).astype(float)

def transform(x, tc):
    if tc == 1: return x
    if tc == 2: return x.diff()
    if tc == 3: return x.diff().diff()
    if tc == 4: return np.log(x)
    if tc == 5: return np.log(x).diff()
    if tc == 6: return np.log(x).diff().diff()
    if tc == 7: return (x / x.shift(1) - 1).diff()
    raise ValueError(tc)

X_all = pd.DataFrame({c: transform(data[c], tcodes[c]) for c in data.columns})
X_all = X_all.drop(columns=DROP_COLS)
X_all = X_all.iloc[2:].reset_index(drop=True)          # bo 2 dong NaN dau do tcode 3/6
dates = dates.iloc[2:].reset_index(drop=True)
# panel can bang: ffill loi nho giua chuoi (chuan thuc hanh), drop cot van NaN
X_all = X_all.ffill()
X_all = X_all.dropna(axis=1)
log(f"Panel: {X_all.shape}, {dates.iloc[0].date()} -> {dates.iloc[-1].date()}")

log_p = np.log(data['CPIAUCSL'].astype(float)).iloc[2:].reset_index(drop=True)
pi = log_p.diff()                                       # inflation thang
T = len(X_all)

def get_models():
    return {
        'LinearReg': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
    }

def factor_panel(t_end):
    """PCA fit CHI tren X_all[:t_end] (guard leakage). Tra ve DataFrame factors + pi."""
    sub = X_all.iloc[:t_end]
    mu, sd = sub.mean(), sub.std(ddof=0).replace(0, 1)
    Z = (sub - mu) / sd
    pca = PCA(n_components=N_FACT, random_state=0)
    F = pca.fit_transform(Z.values)
    df = pd.DataFrame(F, columns=[f'F{i+1}' for i in range(N_FACT)])
    df['PI'] = pi.iloc[:t_end].values
    return df

def build_xy(fp, h, upto=None):
    """Features tai tau (lags 0..3 cua factors + PI), target = sum PI(tau+1..tau+h)."""
    n = len(fp) if upto is None else upto
    feat = {}
    for c in fp.columns:
        for l in range(NLAGS):
            feat[f'{c}_l{l}'] = fp[c].shift(l)
    Xf = pd.DataFrame(feat)
    yh = fp['PI'].shift(-1).rolling(h).sum().shift(-(h - 1))   # sum tau+1..tau+h
    valid = Xf.iloc[:n].dropna().index.intersection(yh.iloc[:n].dropna().index)
    return Xf.loc[valid], yh.loc[valid], Xf

rows = []
for h in HORIZONS:
    log(f"=== h={h} ===")
    targets = list(range(T - N_OOS, T))                  # target months (index)
    origins = [tt - h for tt in targets]
    y_true_log = np.array([log_p.iloc[tt] for tt in targets])
    y_true = np.exp(y_true_log)
    nv = np.exp(np.array([log_p.iloc[o] for o in origins]))             # naive-h
    e_naive = y_true - nv

    # ---- Benchmarks ----
    ao, ar, ll = [], [], []
    for o in origins:
        hist_lp = log_p.iloc[:o + 1]
        dl = hist_lp.diff().dropna()
        ao.append(float(np.exp(hist_lp.iloc[-1] + h * dl.iloc[-12:].mean())))
        try:
            r = sm.tsa.SARIMAX(hist_lp, order=(2, 1, 3), trend='c').fit(disp=False)
            ar.append(float(np.exp(r.forecast(h).iloc[-1])))
        except Exception:
            ar.append(np.nan)
        try:
            u = sm.tsa.UnobservedComponents(dl, level='llevel').fit(disp=False)
            ll.append(float(np.exp(hist_lp.iloc[-1] + h * u.forecast(1).iloc[0])))
        except Exception:
            ll.append(np.nan)
    benches = {'NaiveH': nv, 'AO_H': np.array(ao), 'ARIMA_H': np.array(ar), 'LocalLevel_H': np.array(ll)}
    e_ar = y_true - benches['ARIMA_H']
    for nm, p in benches.items():
        e_b = y_true - p
        dmn, pn = pc.dm_test_hln(e_b, e_naive, h=h)
        rows.append(dict(h=h, Arm='benchmark', Model=nm, RMSE=float(np.sqrt(np.nanmean(e_b**2))),
                         DM_vs_ARIMA=np.nan, p_vs_ARIMA=np.nan, CW=np.nan, p_CW=np.nan))
    log("   benchmarks: " + ", ".join(f"{k}={np.sqrt(np.nanmean((y_true-v)**2)):.3f}" for k, v in benches.items()))

    # ---- ML factors arm (noaug + sync streams) ----
    preds_noaug = {m: [] for m in get_models()}
    preds_aug = {m: [[] for _ in range(R_STREAMS)] for m in get_models()}
    ridge_preds = []
    for j, o in enumerate(origins):
        fp = factor_panel(o + 1)                          # data den thang o (inclusive)
        Xtr, ytr, Xf_full = build_xy(fp, h, upto=o + 1 - h)
        x_te = Xf_full.iloc[[o]]                          # features tai origin o
        anchor = log_p.iloc[o]
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            preds_noaug[mname].append(float(np.exp(anchor + model.predict(x_te)[0])))
        # sync augmentation tren panel [factors + PI]
        for r_ in range(R_STREAMS):
            rng = np.random.default_rng(pc.MASTER_SEED * 1000 + o + r_ * 1_000_000)
            Xs, ys = [Xtr], [ytr]
            for _ in range(NCOPIES):
                fp_aug = pc.augment_flex(fp.dropna().reset_index(drop=True), 'sync',
                                         intensity='mild', rng=rng)
                Xa, ya, _ = build_xy(fp_aug, h, upto=len(fp_aug) - h)
                Xs.append(Xa); ys.append(ya)
            Xtr_a = pd.concat(Xs, ignore_index=True); ytr_a = pd.concat(ys, ignore_index=True)
            for mname, model in get_models().items():
                model.fit(Xtr_a, ytr_a)
                preds_aug[mname][r_].append(float(np.exp(anchor + model.predict(x_te)[0])))
        # RidgeFull: 121 vars x 4 lags
        sub = X_all.iloc[:o + 1]
        mu, sd = sub.mean(), sub.std(ddof=0).replace(0, 1)
        Z = ((X_all - mu) / sd)
        featR = {f'{c}_l{l}': Z[c].shift(l) for c in Z.columns for l in range(NLAGS)}
        XR = pd.DataFrame(featR)
        yh = pi.shift(-1).rolling(h).sum().shift(-(h - 1))
        valid = XR.iloc[:o + 1 - h].dropna().index.intersection(yh.iloc[:o + 1 - h].dropna().index)
        rg = Ridge(alpha=10.0)
        rg.fit(XR.loc[valid], yh.loc[valid])
        ridge_preds.append(float(np.exp(anchor + rg.predict(XR.iloc[[o]])[0])))
        if (j + 1) % 20 == 0:
            log(f"   origin {j+1}/{N_OOS}")

    for mname in get_models():
        e0 = y_true - np.array(preds_noaug[mname])
        dm0, p0 = pc.dm_test_hln(e0, e_ar, h=h)
        rows.append(dict(h=h, Arm='factors_noaug', Model=mname, RMSE=float(np.sqrt(np.mean(e0**2))),
                         DM_vs_ARIMA=dm0, p_vs_ARIMA=p0, CW=np.nan, p_CW=np.nan))
        avg = np.mean(np.array(preds_aug[mname]), axis=0)
        ea = y_true - avg
        dma, pa = pc.dm_test_hln(ea, e_ar, h=h)
        cw, pcw = pc.clark_west(e0, ea, preds_noaug[mname], avg)
        rows.append(dict(h=h, Arm='factors_sync', Model=mname, RMSE=float(np.sqrt(np.mean(ea**2))),
                         DM_vs_ARIMA=dma, p_vs_ARIMA=pa, CW=cw, p_CW=pcw))
    eR = y_true - np.array(ridge_preds)
    dmR, pR = pc.dm_test_hln(eR, e_ar, h=h)
    rows.append(dict(h=h, Arm='ridge_full484', Model='Ridge', RMSE=float(np.sqrt(np.mean(eR**2))),
                     DM_vs_ARIMA=dmR, p_vs_ARIMA=pR, CW=np.nan, p_CW=np.nan))
    # Combination: EW{best-noaug-ML, ARIMA}
    for mname in get_models():
        cmb = (np.array(preds_noaug[mname]) + benches['ARIMA_H']) / 2
        ec = y_true - cmb
        dmc, pcb = pc.dm_test_hln(ec, e_ar, h=h)
        rows.append(dict(h=h, Arm='EW_ML_ARIMA', Model=mname, RMSE=float(np.sqrt(np.nanmean(ec**2))),
                         DM_vs_ARIMA=dmc, p_vs_ARIMA=pcb, CW=np.nan, p_CW=np.nan))
    df_now = pd.DataFrame(rows)
    df_now.to_csv(f"{OUT}/C35_multihorizon.csv", index=False)
    log(f"   h={h} xong:\n" + df_now[df_now.h == h].round(4).to_string(index=False))

log("C35 HOAN TAT.")
