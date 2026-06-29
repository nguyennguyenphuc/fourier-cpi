# -*- coding: utf-8 -*-
"""
C4 — TINH CHINH NOISE-BAND AUGMENTATION (theo DR5: TFT/BPR framing).
Arms (dlog space, CPI h=1, window 120, mild, 5 copies, 10 streams):
  - cutoff sweep: shuffle-only voi nguong noise-band ∈ {12, 18, 24, 36} thang
  - partial shuffle: cutoff 18, shuffle_frac ∈ {0.3, 0.6}
  - IAAFT-SYNCHRONIZED (novel — khoang trong van lieu): per-series IAAFT 10 vong
    voi hoan vi pha KHOI TAO chung cho moi bien (giu cross-variable synchronization)
  - dose: arm tot nhat chay them copies ∈ {2, 10}
So sanh: baseline khong aug + canonical noiseonly(18, 1.0). DM-HLN + Holm.
Output: results/C4_noiseband_tuning.csv
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.fft import fft, ifft
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
CSV = os.path.join(HERE, '..', 'CPI_Features_data_Final.csv')
N_OOS, WIN, NCOPIES, R_STREAMS = 60, 120, 5, 10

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

# ---------------- Augment variants ----------------
def noise_indices(N, cutoff):
    pos = []
    for i in range(1, N // 2 + 1):
        if (N / i) < cutoff:
            pos.append(i)
    return np.array(pos)

def shuffle_band(df, cutoff, frac, rng):
    """Xao tron pha dong bo tren dai period < cutoff; chi frac ti le bins."""
    cols = list(df.columns)
    mu, sd = df.mean(), df.std(ddof=0)
    Z = (df - mu) / sd
    N = len(Z)
    pos = noise_indices(N, cutoff)
    k = max(2, int(frac * len(pos)))
    chosen = rng.choice(pos, size=k, replace=False)
    perm = rng.permutation(chosen)
    out = {}
    for c in cols:
        F = fft(Z[c].values)
        ph = np.angle(F).copy(); mg = np.abs(F).copy()
        for o_, s_ in zip(chosen, perm):
            F[o_] = mg[o_] * np.exp(1j * ph[s_])
        for i in chosen:
            if N - i < N: F[N - i] = np.conjugate(F[i])
        out[c] = np.real(ifft(F))
    return pd.DataFrame(out, index=df.index) * sd + mu

def iaaft_sync(df, cutoff, rng, n_iter=10):
    """
    IAAFT dong bo hoa: khoi tao bang phase-shuffle DONG BO tren noise band,
    sau do moi bien lap (spectrum-match -> rank-remap ve phan phoi bien do goc).
    Giu: phan phoi bien do (marginal) + spectrum tung bien + khoi tao pha chung.
    """
    cols = list(df.columns)
    mu, sd = df.mean(), df.std(ddof=0)
    Z = (df - mu) / sd
    N = len(Z)
    pos = noise_indices(N, cutoff)
    perm = rng.permutation(pos)
    out = {}
    for c in cols:
        x = Z[c].values
        F0 = fft(x); amp0 = np.abs(F0)
        sorted_x = np.sort(x)
        # khoi tao: shuffle pha dong bo tren noise band
        F = F0.copy(); ph = np.angle(F0)
        for o_, s_ in zip(pos, perm):
            F[o_] = amp0[o_] * np.exp(1j * ph[s_])
        for i in pos:
            F[N - i] = np.conjugate(F[i])
        s = np.real(ifft(F))
        for _ in range(n_iter):
            # 1) ap pho goc (giu pha hien tai)
            Fs = fft(s)
            s = np.real(ifft(amp0 * np.exp(1j * np.angle(Fs))))
            # 2) rank-remap ve phan phoi goc
            ranks = np.argsort(np.argsort(s))
            s = sorted_x[ranks]
        out[c] = s
    return pd.DataFrame(out, index=df.index) * sd + mu

# ---------------- Setup ----------------
log("Load ...")
D = pc.load_and_decompose(CSV)
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total
df_dlog_full = df_log.diff()
oos_range = list(range(N_total - N_OOS, N_total))
y_true = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t] for t in oos_range])
lags_e1 = json.load(open(f"{OUT}/E1_lags.json"))
core_e1 = sorted(set(list(lags_e1.keys()) + [pc.TARGET]))

ARMS = [
    ('cut12_f100', lambda p, rng: shuffle_band(p, 12, 1.0, rng)),
    ('cut18_f100', lambda p, rng: shuffle_band(p, 18, 1.0, rng)),   # canonical
    ('cut24_f100', lambda p, rng: shuffle_band(p, 24, 1.0, rng)),
    ('cut36_f100', lambda p, rng: shuffle_band(p, 36, 1.0, rng)),
    ('cut18_f030', lambda p, rng: shuffle_band(p, 18, 0.3, rng)),
    ('cut18_f060', lambda p, rng: shuffle_band(p, 18, 0.6, rng)),
    ('iaaft_sync18', lambda p, rng: iaaft_sync(p, 18, rng)),
]

def rmse(p): return float(np.sqrt(np.mean((y_true - np.asarray(p)) ** 2)))

def run_arm(aug_fn, stream, n_copies=NCOPIES):
    preds = {m: [] for m in MODELS}
    for j, t in enumerate(oos_range):
        raw_t = RAW_OFFSET + t
        panel = df_dlog_full.iloc[max(1, raw_t - WIN):raw_t].reset_index(drop=True)
        placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
        X_te, _ = pc.make_test_features(panel, placeholder, lags_e1)
        anchor = df_log[pc.TARGET].iloc[raw_t - 1]
        rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t + stream * 1_000_000)
        X0, y0 = pc.make_features(panel, lags_e1)
        Xs, ys = [X0], [y0]
        for _ in range(n_copies):
            df_aug = aug_fn(panel[core_e1], rng)
            Xa, ya = pc.make_features(df_aug, lags_e1)
            Xs.append(Xa); ys.append(ya)
        Xtr, ytr = pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)
        for mname in MODELS:
            model = get_models()[mname]
            model.fit(Xtr, ytr)
            preds[mname].append(float(np.exp(anchor + model.predict(X_te)[0])))
    return preds

# Baseline
base = {m: [] for m in MODELS}
for j, t in enumerate(oos_range):
    raw_t = RAW_OFFSET + t
    panel = df_dlog_full.iloc[max(1, raw_t - WIN):raw_t].reset_index(drop=True)
    placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
    X_te, _ = pc.make_test_features(panel, placeholder, lags_e1)
    anchor = df_log[pc.TARGET].iloc[raw_t - 1]
    X0, y0 = pc.make_features(panel, lags_e1)
    for mname in MODELS:
        model = get_models()[mname]
        model.fit(X0, y0)
        base[mname].append(float(np.exp(anchor + model.predict(X_te)[0])))
e_base = {m: y_true - np.array(base[m]) for m in MODELS}
log("baseline: " + ", ".join(f"{m}={rmse(base[m]):.4f}" for m in MODELS))

rows = []
arm_seedavg = {}
for name, fn in ARMS:
    allp = {m: [] for m in MODELS}
    for r in range(R_STREAMS):
        p_ = run_arm(fn, r)
        for m in MODELS:
            allp[m].append(p_[m])
    for m in MODELS:
        avg = np.mean(allp[m], axis=0)
        arm_seedavg[(name, m)] = avg
        e_a = y_true - avg
        dm, p = pc.dm_test_hln(e_a, e_base[m])
        sd = float(np.std([rmse(x) for x in allp[m]]))
        rows.append(dict(Arm=name, Model=m, RMSE_seedavg=rmse(avg), RMSE_sd=sd,
                         DM_vs_base=dm, p_vs_base=p))
    log(f"{name} xong: " + ", ".join(f"{m}={rmse(np.mean(allp[m],axis=0)):.4f}" for m in MODELS))
df_c4 = pd.DataFrame(rows)
df_c4.to_csv(f"{OUT}/C4_noiseband_tuning.csv", index=False)

# Dose sweep tren arm tot nhat (theo XGB)
best_arm = df_c4[df_c4.Model == 'XGBoost'].sort_values('RMSE_seedavg').iloc[0]['Arm']
fn = dict(ARMS)[best_arm]
log(f"Dose sweep tren arm tot nhat: {best_arm}")
for nc in [2, 10]:
    allp = {m: [] for m in MODELS}
    for r in range(R_STREAMS):
        p_ = run_arm(fn, r, n_copies=nc)
        for m in MODELS:
            allp[m].append(p_[m])
    for m in MODELS:
        avg = np.mean(allp[m], axis=0)
        e_a = y_true - avg
        dm, p = pc.dm_test_hln(e_a, e_base[m])
        rows.append(dict(Arm=f"{best_arm}_copies{nc}", Model=m, RMSE_seedavg=rmse(avg),
                         RMSE_sd=float(np.std([rmse(x) for x in allp[m]])), DM_vs_base=dm, p_vs_base=p))
    log(f"copies={nc} xong")
df_c4 = pd.DataFrame(rows)
df_c4.to_csv(f"{OUT}/C4_noiseband_tuning.csv", index=False)
log("C4:\n" + df_c4.round(4).to_string(index=False))
log("C4 HOAN TAT.")
