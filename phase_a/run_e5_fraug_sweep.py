# -*- coding: utf-8 -*-
"""
E5: FrAug Parameter Sweep
    FreqMask mask_frac ∈ {0.05,0.10,0.15,0.20,0.30} × {LR, RF, XGB}
    FreqMix  mix_frac  ∈ {0.10,0.20,0.30,0.40}       × {LR, RF, XGB}
    10 streams, 60 rolling origins, WIN=120, NCOPIES=1

E6: Band-Selective Augmentation Ablation
    Arms: noaug | freqmask_wideband | freqmask_bc | freqmix_wideband | freqmix_bc | sync_mild
    10 streams, 60 rolling origins, WIN=120
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.fft import fft, ifft
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

# ── paths ─────────────────────────────────────────────────────────────
CSV  = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPI_Features_data_Final.csv')
OUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

# ── global config (mirrors run_phase_b.py) ───────────────────────────
WIN     = 120
N_OOS   = 60
NCOPIES = 1
NSTREAMS_E5 = 10
NSTREAMS_E6 = 10

def log(msg): print(msg, flush=True)

def get_models():
    return {
        'LR':  LinearRegression(),
        'RF':  RandomForestRegressor(n_estimators=200, max_depth=5,
                                     random_state=pc.MASTER_SEED, n_jobs=-1),
        'XGB': XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            random_state=pc.MASTER_SEED, verbosity=0),
    }

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

# ── load data (once) ─────────────────────────────────────────────────
log("Loading data …")
D = pc.load_and_decompose(CSV)
df_raw      = D['df_raw']
df_log      = D['df_log']
df_stat     = D['df_stationary']
N_total     = len(df_stat)
RAW_OFFSET  = len(df_log) - N_total
df_dlog_full = df_log.diff()

oos_range = list(range(N_total - N_OOS, N_total))

# ── lag / core selection (reuse baseline from full dataset pre-OOS) ───
pre_window = df_dlog_full.iloc[RAW_OFFSET: RAW_OFFSET + N_total - N_OOS].dropna()
cands = pc.candidate_lags(pre_window, target=pc.TARGET)
LAGS  = pc.sbic_stepwise(pre_window, cands, target=pc.TARGET)
CORE_COLS = sorted(set(list(LAGS.keys()) + [pc.TARGET]))

Y_TRUE = np.array([df_raw[pc.TARGET].iloc[RAW_OFFSET + t] for t in oos_range])

# ── band-selective helpers (inline; pipeline_core has wideband only) ──
def _aug_freqmask_bc(df, rng, mask_frac=0.1):
    """FreqMask restricted to BC-band (18–96 month periods)."""
    N = len(df)
    mu, sd = df.mean(), df.std(ddof=0)
    sd = sd.replace(0, 1e-12)
    Z = (df - mu) / sd
    bc_pos, _ = pc._band_indices(N)
    if len(bc_pos) == 0:
        return df.copy()
    n_mask = max(1, int(mask_frac * len(bc_pos)))
    out = {}
    for c in df.columns:
        F = fft(Z[c].values)
        k = rng.choice(bc_pos, size=n_mask, replace=False)
        F[k] = 0
        for i in k:
            if N - i < N:
                F[N - i] = 0
        out[c] = np.real(ifft(F))
    return pd.DataFrame(out, index=df.index) * sd + mu

def _aug_freqmix_bc(df, rng, mix_frac=0.2, block_len=12):
    """FreqMix restricted to BC-band."""
    donor = pc.aug_mbb(df, rng, block_len)
    N = len(df)
    mu, sd = df.mean(), df.std(ddof=0)
    sd = sd.replace(0, 1e-12)
    dmu, dsd = donor.mean(), donor.std(ddof=0)
    dsd = dsd.replace(0, 1e-12)
    Z  = (df - mu) / sd
    Zd = (donor - dmu) / dsd
    bc_pos, _ = pc._band_indices(N)
    if len(bc_pos) == 0:
        return df.copy()
    n_mix = max(1, int(mix_frac * len(bc_pos)))
    out = {}
    for c in df.columns:
        F  = fft(Z[c].values)
        Fd = fft(Zd[c].values)
        k  = rng.choice(bc_pos, size=n_mix, replace=False)
        F[k] = Fd[k]
        for i in k:
            F[N - i] = np.conjugate(F[i])
        out[c] = np.real(ifft(F))
    return pd.DataFrame(out, index=df.index) * sd + mu

# ── single rolling-origin evaluation ─────────────────────────────────
def eval_one_stream(aug_fn, stream_id, models=None):
    """
    Run 60 rolling origins for one stream.
    aug_fn(panel_core, rng) -> augmented DataFrame
    Returns per-origin predictions dict {model: [pred_0 .. pred_59]}.
    """
    models = models or get_models()
    preds = {m: [] for m in models}

    for t in oos_range:
        raw_t = RAW_OFFSET + t
        lo    = max(1, raw_t - WIN)
        panel = df_dlog_full.iloc[lo:raw_t].reset_index(drop=True)
        anchor = df_log[pc.TARGET].iloc[raw_t - 1]

        # feature matrices from original data
        panel_core = panel[CORE_COLS]
        placeholder = pd.DataFrame({c: [0.0] for c in panel_core.columns})
        X_te, _ = pc.make_test_features(panel_core, placeholder, LAGS)
        X0, y0  = pc.make_features(panel_core, LAGS, target=pc.TARGET)

        rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t + stream_id * 1_000_000)

        if aug_fn is None:
            Xtr, ytr = X0, y0
        else:
            df_aug = aug_fn(panel_core, rng)
            Xa, ya = pc.make_features(df_aug, LAGS, target=pc.TARGET)
            Xtr = pd.concat([X0, Xa], ignore_index=True)
            ytr = pd.concat([y0, ya], ignore_index=True)

        for mname, model in models.items():
            model.fit(Xtr, ytr)
            preds[mname].append(float(np.exp(anchor + model.predict(X_te)[0])))

    return preds

# ═══════════════════════════════════════════════════════════════════════
# E5 — FrAug Parameter Sweep
# ═══════════════════════════════════════════════════════════════════════
log("\n=== E5: FrAug Parameter Sweep ===")

mask_fracs = [0.05, 0.10, 0.15, 0.20, 0.30]
mix_fracs  = [0.10, 0.20, 0.30, 0.40]

rows_e5 = []

# FreqMask sweep
for mf in mask_fracs:
    log(f"  FreqMask mask_frac={mf} …")
    aug_fn = lambda panel, rng, _mf=mf: pc.aug_freqmask(panel, rng, mask_frac=_mf)
    for s in range(NSTREAMS_E5):
        preds = eval_one_stream(aug_fn, s)
        for model_name, pred_list in preds.items():
            rows_e5.append(dict(
                AugType='FreqMask', Param=mf,
                Stream=s, Model=model_name,
                RMSE=rmse(Y_TRUE, pred_list),
            ))

# FreqMix sweep
for mf in mix_fracs:
    log(f"  FreqMix mix_frac={mf} …")
    aug_fn = lambda panel, rng, _mf=mf: pc.aug_freqmix(panel, rng, mix_frac=_mf)
    for s in range(NSTREAMS_E5):
        preds = eval_one_stream(aug_fn, s)
        for model_name, pred_list in preds.items():
            rows_e5.append(dict(
                AugType='FreqMix', Param=mf,
                Stream=s, Model=model_name,
                RMSE=rmse(Y_TRUE, pred_list),
            ))

df_e5 = pd.DataFrame(rows_e5)
df_e5.to_csv(f"{OUT}/E5_fraug_sweep.csv", index=False)
log(f"E5 saved → {OUT}/E5_fraug_sweep.csv  ({len(df_e5)} rows)")
log(df_e5.groupby(['AugType','Param','Model'])['RMSE'].mean().round(4).to_string())

# ═══════════════════════════════════════════════════════════════════════
# E6 — Band-Selective Ablation
# ═══════════════════════════════════════════════════════════════════════
log("\n=== E6: Band-Selective Augmentation Ablation ===")

arms = {
    'noaug':             None,
    'freqmask_wideband': lambda p, r: pc.aug_freqmask(p, r, mask_frac=0.10),
    'freqmask_bc':       lambda p, r: _aug_freqmask_bc(p, r, mask_frac=0.10),
    'freqmix_wideband':  lambda p, r: pc.aug_freqmix(p, r, mix_frac=0.20),
    'freqmix_bc':        lambda p, r: _aug_freqmix_bc(p, r, mix_frac=0.20),
    'sync_mild':         lambda p, r: pc.augment_flex(p, 'sync', intensity='mild', rng=r),
}

rows_e6 = []
for arm_name, aug_fn in arms.items():
    log(f"  Arm: {arm_name} …")
    for s in range(NSTREAMS_E6):
        preds = eval_one_stream(aug_fn, s)
        for model_name, pred_list in preds.items():
            rows_e6.append(dict(
                Arm=arm_name, Stream=s, Model=model_name,
                RMSE=rmse(Y_TRUE, pred_list),
            ))

df_e6 = pd.DataFrame(rows_e6)
df_e6.to_csv(f"{OUT}/E6_band_selective.csv", index=False)
log(f"E6 saved → {OUT}/E6_band_selective.csv  ({len(df_e6)} rows)")
log(df_e6.groupby(['Arm','Model'])['RMSE'].mean().round(4).to_string())

log("\nDone: E5 + E6")
