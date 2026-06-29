# -*- coding: utf-8 -*-
"""
PHASE B — Thực nghiệm bổ sung theo Revision Roadmap (Stage 4).

E4a  Seed-sweep E3 (20 streams): mean±SD, ordering frequency, DM/CW trên seed-averaged forecasts
E4b  Window ladder (60/90/120/180/240/full): tách recency vs scarcity vs augmentation
E4c  External baselines: MBB / Jitter / FreqMask / FreqMix (10 streams)
E4d  Mechanism arms: noiseonly / sync_nonoise / chaos_matched (variance-matched, 10 streams)
E4e  Benchmarks trong E3: AO + ARIMA error series + DM(sync-XGB vs ARIMA/AO)
E4f  Second target: WPSFD49207 (PPI finished goods), cùng thiết kế E3 (10 streams)
E4g  Multiplicity: Holm adjustment + ordering binomial + all-3-models joint frequency
Moi setting: dlog space, window 120 thang (tru E4b), mild intensity, 5 copies, 60 origins.
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import statsmodels.api as sm
from itertools import product
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'CPI_Features_data_Final.csv')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
N_OOS, WIN, NCOPIES = 60, 120, 5
R_MAIN, R_SMALL = 20, 10

t0 = time.time()
def log(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)

def get_models():
    return {
        'LinearReg': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
    }
MODELS = list(get_models().keys())

log("Load ...")
D = pc.load_and_decompose(CSV)
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total
df_dlog_full = df_log.diff()
oos_range = list(range(N_total - N_OOS, N_total))
pre_raw_end = RAW_OFFSET + N_total - N_OOS

def target_setup(target):
    """Lag selection pre-OOS trong dlog space cho target chỉ định."""
    pre = df_dlog_full.iloc[1:pre_raw_end].reset_index(drop=True)
    cands = pc.candidate_lags(pre, target=target)
    lags = pc.sbic_stepwise(pre, cands, target=target)
    core = sorted(set(list(lags.keys()) + [target]))
    y_true = np.array([df_raw[target].iloc[RAW_OFFSET + t] for t in oos_range])
    y_naive = np.array([df_raw[target].iloc[RAW_OFFSET + t - 1] for t in oos_range])
    return lags, core, y_true, y_naive

LAGS, CORE, Y_TRUE, Y_NAIVE = target_setup(pc.TARGET)
E_NAIVE = Y_TRUE - Y_NAIVE
log(f"lags (CPI, dlog, pre-OOS): {LAGS}")

def make_aug(panel, kind, rng, **kw):
    if kind in ('chaos', 'warper', 'sync', 'noiseonly', 'chaos_matched'):
        return pc.augment_flex(panel[CORE_CUR], kind, intensity='mild', rng=rng, **kw)
    if kind == 'sync_nonoise':
        return pc.augment_flex(panel[CORE_CUR], 'sync', intensity='mild', rng=rng, noise_shuffle=False)
    if kind == 'mbb':
        return pc.aug_mbb(panel[CORE_CUR], rng)
    if kind == 'jitter':
        return pc.aug_jitter(panel[CORE_CUR], rng)
    if kind == 'freqmask':
        return pc.aug_freqmask(panel[CORE_CUR], rng)
    if kind == 'freqmix':
        return pc.aug_freqmix(panel[CORE_CUR], rng)
    raise ValueError(kind)

def run_config(kind, stream, target=pc.TARGET, lags=None, core=None, window=WIN,
               n_copies=NCOPIES, models=None, **aug_kw):
    """Chạy 1 cấu hình qua 60 origins; trả về dict model -> (preds, errors)."""
    global CORE_CUR
    lags = lags or LAGS
    CORE_CUR = core or CORE
    models = models or MODELS
    y_true = Y_TRUE if target == pc.TARGET else None
    preds = {m: [] for m in models}
    for j, t in enumerate(oos_range):
        raw_t = RAW_OFFSET + t
        lo = 1 if window is None else max(1, raw_t - window)
        panel = df_dlog_full.iloc[lo:raw_t].reset_index(drop=True)
        placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
        X_te, _ = pc.make_test_features(panel, placeholder, lags)
        anchor = df_log[target].iloc[raw_t - 1]
        X0, y0 = pc.make_features(panel, lags, target=target)
        if kind == 'baseline':
            Xtr, ytr = X0, y0
        else:
            rng = np.random.default_rng(pc.MASTER_SEED * 1000 + t + stream * 1_000_000)
            Xs, ys = [X0], [y0]
            for _ in range(n_copies):
                df_aug = make_aug(panel, kind, rng, **aug_kw)
                Xa, ya = pc.make_features(df_aug, lags, target=target)
                Xs.append(Xa); ys.append(ya)
            Xtr, ytr = pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)
        for mname in models:
            model = get_models()[mname]
            model.fit(Xtr, ytr)
            preds[mname].append(float(np.exp(anchor + model.predict(X_te)[0])))
    return preds

def rmse(y_true, preds):
    return float(np.sqrt(np.mean((y_true - np.array(preds)) ** 2)))

# =====================================================================
# E4a — SEED SWEEP (20 streams, mild/5, 3 kich ban + baseline)
# =====================================================================
log("E4a: seed sweep ...")
base_preds = run_config('baseline', 0)
base_rmse = {m: rmse(Y_TRUE, base_preds[m]) for m in MODELS}
log(f"   baseline RMSE: { {m: round(v,4) for m,v in base_rmse.items()} }")

sweep = {}      # (kind, stream) -> preds dict
rows = []
for kind in ['chaos', 'warper', 'sync']:
    for r in range(R_MAIN):
        sweep[(kind, r)] = run_config(kind, r)
        for m in MODELS:
            rows.append(dict(Scenario=kind, Stream=r, Model=m,
                             RMSE=rmse(Y_TRUE, sweep[(kind, r)][m])))
    log(f"   {kind}: 20 streams xong")
df_sweep = pd.DataFrame(rows)
df_sweep.to_csv(f"{OUT}/E4a_seed_sweep.csv", index=False)

# Ordering frequency per stream per model
def stats_binom(k, n):
    from scipy import stats as st
    return st.binomtest(k, n, 0.5, alternative='greater').pvalue

ord_rows = []
for m in MODELS:
    full_ord, sync_beats_chaos, sync_beats_base = 0, 0, 0
    for r in range(R_MAIN):
        rs = {k: rmse(Y_TRUE, sweep[(k, r)][m]) for k in ['chaos', 'warper', 'sync']}
        if rs['sync'] < rs['warper'] < rs['chaos']:
            full_ord += 1
        if rs['sync'] < rs['chaos']:
            sync_beats_chaos += 1
        if rs['sync'] < base_rmse[m]:
            sync_beats_base += 1
    ord_rows.append(dict(Model=m, full_ordering=f"{full_ord}/{R_MAIN}",
                         sync_lt_chaos=f"{sync_beats_chaos}/{R_MAIN}",
                         sync_lt_baseline=f"{sync_beats_base}/{R_MAIN}",
                         p_sync_lt_chaos_binom=stats_binom(sync_beats_chaos, R_MAIN)))
df_ord = pd.DataFrame(ord_rows)
df_ord.to_csv(f"{OUT}/E4a_ordering.csv", index=False)
log("   ordering:\n" + df_ord.to_string(index=False))

# Seed-averaged forecasts -> DM(HLN) + Clark-West vs baseline
inf_rows = []
seedavg_preds = {}
for kind in ['chaos', 'warper', 'sync']:
    for m in MODELS:
        avg = np.mean([sweep[(kind, r)][m] for r in range(R_MAIN)], axis=0)
        seedavg_preds[(kind, m)] = avg
        e_aug = Y_TRUE - avg
        e_b = Y_TRUE - np.array(base_preds[m])
        dm, p_dm = pc.dm_test_hln(e_aug, e_b)
        cw, p_cw = pc.clark_west(e_b, e_aug, base_preds[m], avg)
        inf_rows.append(dict(Scenario=kind, Model=m,
                             RMSE_seedavg=rmse(Y_TRUE, avg),
                             RMSE_mean=df_sweep[(df_sweep.Scenario == kind) & (df_sweep.Model == m)].RMSE.mean(),
                             RMSE_sd=df_sweep[(df_sweep.Scenario == kind) & (df_sweep.Model == m)].RMSE.std(),
                             DM_vs_base=dm, p_DM=p_dm, CW_vs_base=cw, p_CW=p_cw,
                             RMSE_baseline=base_rmse[m]))
df_inf = pd.DataFrame(inf_rows)
df_inf.to_csv(f"{OUT}/E4a_inference.csv", index=False)
pd.DataFrame({'y_true': Y_TRUE,
              **{f"base|{m}": base_preds[m] for m in MODELS},
              **{f"{k}|{m}": seedavg_preds[(k, m)] for k, m in seedavg_preds}}
             ).to_csv(f"{OUT}/E4a_predictions.csv", index=False)
log("   inference:\n" + df_inf.round(4).to_string(index=False))

# =====================================================================
# E4g — MULTIPLICITY: Holm tren 9 cell p_DM (mild/5 family)
# =====================================================================
fam = df_inf[['Scenario', 'Model', 'p_DM']].copy().sort_values('p_DM').reset_index(drop=True)
mlt = len(fam)
# Holm: adjusted_i = max_{j<=i} (m-j)*p_j, monotone
adj, run = [], 0.0
for i, p in enumerate(fam.p_DM):
    run = max(run, (mlt - i) * p)
    adj.append(min(1.0, run))
fam['p_holm'] = adj
fam.to_csv(f"{OUT}/E4g_multiplicity.csv", index=False)
log("E4g (Holm):\n" + fam.round(4).to_string(index=False))

# =====================================================================
# E4e — BENCHMARKS: AO + ARIMA error series + DM vs sync seedavg
# =====================================================================
log("E4e: benchmarks AO/ARIMA + DM ...")
log_cpi = df_log[pc.TARGET]
ao_preds, ar_preds = [], []
for t in oos_range:
    hist = log_cpi.iloc[:RAW_OFFSET + t]
    ao_preds.append(float(np.exp(hist.iloc[-1] + hist.diff().dropna().iloc[-12:].mean())))
    r = sm.tsa.SARIMAX(hist, order=(2, 1, 3), trend='c').fit(disp=False)
    ar_preds.append(float(np.exp(r.forecast(1).iloc[0])))
rows = []
for bench_name, bench in [('ARIMA', ar_preds), ('AtkesonOhanian', ao_preds)]:
    e_bench = Y_TRUE - np.array(bench)
    for m in MODELS:
        e_sync = Y_TRUE - seedavg_preds[('sync', m)]
        dm, p = pc.dm_test_hln(e_sync, e_bench)
        rows.append(dict(Benchmark=bench_name, RMSE_bench=rmse(Y_TRUE, bench), Model=m,
                         RMSE_sync=rmse(Y_TRUE, seedavg_preds[('sync', m)]), DM=dm, p=p))
df_e4e = pd.DataFrame(rows)
df_e4e.to_csv(f"{OUT}/E4e_bench_dm.csv", index=False)
log("   E4e:\n" + df_e4e.round(4).to_string(index=False))

# =====================================================================
# E4b — WINDOW LADDER (baseline + sync mild/5 x 5 streams)
# =====================================================================
log("E4b: window ladder ...")
rows = []
for window in [60, 90, 120, 180, 240, None]:
    bp = run_config('baseline', 0, window=window)
    for m in MODELS:
        rows.append(dict(Window=window or 'full', Kind='baseline', Stream=-1, Model=m,
                         RMSE=rmse(Y_TRUE, bp[m])))
    for r in range(5):
        sp = run_config('sync', r, window=window)
        for m in MODELS:
            rows.append(dict(Window=window or 'full', Kind='sync', Stream=r, Model=m,
                             RMSE=rmse(Y_TRUE, sp[m])))
    log(f"   window={window or 'full'} xong")
df_e4b = pd.DataFrame(rows)
df_e4b.to_csv(f"{OUT}/E4b_window_ladder.csv", index=False)
piv = df_e4b.groupby(['Window', 'Kind', 'Model']).RMSE.mean().unstack(['Kind', 'Model'])
log("   ladder:\n" + piv.round(4).to_string())

# =====================================================================
# E4c — EXTERNAL BASELINES (10 streams)
# =====================================================================
log("E4c: external baselines ...")
rows = []
ext_seedavg = {}
for kind in ['mbb', 'jitter', 'freqmask', 'freqmix']:
    allp = {m: [] for m in MODELS}
    for r in range(R_SMALL):
        p_ = run_config(kind, r)
        for m in MODELS:
            allp[m].append(p_[m])
    for m in MODELS:
        avg = np.mean(allp[m], axis=0)
        ext_seedavg[(kind, m)] = avg
        e_aug = Y_TRUE - avg
        e_b = Y_TRUE - np.array(base_preds[m])
        dm, p = pc.dm_test_hln(e_aug, e_b)
        e_sync = Y_TRUE - seedavg_preds[('sync', m)]
        dm_s, p_s = pc.dm_test_hln(e_sync, e_aug)   # <0: sync tot hon ext
        rows.append(dict(Method=kind, Model=m, RMSE_seedavg=rmse(Y_TRUE, avg),
                         DM_vs_base=dm, p_vs_base=p, DM_sync_vs_this=dm_s, p_sync_vs_this=p_s))
    log(f"   {kind} xong")
df_e4c = pd.DataFrame(rows)
df_e4c.to_csv(f"{OUT}/E4c_external_baselines.csv", index=False)
log("   E4c:\n" + df_e4c.round(4).to_string(index=False))

# =====================================================================
# E4d — MECHANISM ARMS: noiseonly / sync_nonoise / chaos_matched
# =====================================================================
log("E4d: mechanism arms ...")
# Calibrate chaos_matched: tim scale s sao cho mean|drho|_band ~ sync-mild
pre_panel = df_dlog_full.iloc[1:pre_raw_end].reset_index(drop=True)[CORE]
def band_dev(kind, s=None, n_rep=3):
    devs = []
    for i in range(n_rep):
        rng = np.random.default_rng(1234 + i)
        kw = {}
        if kind == 'chaos_matched':
            kw = dict(chaos_phase_max=s * np.pi / 8, chaos_amp_halfwidth=s * 0.2)
        global CORE_CUR
        CORE_CUR = CORE
        df_aug = pc.augment_flex(pre_panel, kind if kind != 'chaos_matched' else 'chaos_matched',
                                 intensity='mild', rng=rng, **kw)
        # band-filter so sanh
        from scipy.fft import fft as _f, ifft as _if
        N = len(pre_panel)
        bc_pos, _ = pc._band_indices(N)
        def bf(dfin):
            o = {}
            for c in dfin.columns:
                F = _f(((dfin[c] - dfin[c].mean()) / dfin[c].std(ddof=0)).values)
                G = np.zeros_like(F); G[bc_pos] = F[bc_pos]
                for ii in bc_pos: G[N - ii] = np.conjugate(F[ii])
                o[c] = np.real(_if(G))
            return pd.DataFrame(o)
        mx, mn = pc.cross_corr_preservation(bf(pre_panel), bf(df_aug))
        devs.append(mn)
    return float(np.mean(devs))

target_dev = band_dev('sync')
lo_s, hi_s = 0.05, 1.0
for _ in range(8):
    mid = (lo_s + hi_s) / 2
    d = band_dev('chaos_matched', mid)
    if d > target_dev: hi_s = mid
    else: lo_s = mid
s_star = (lo_s + hi_s) / 2
achieved = band_dev('chaos_matched', s_star)
log(f"   sync-mild band dev = {target_dev:.4f}; chaos_matched s* = {s_star:.3f} (dev {achieved:.4f})")

rows = []
arms = [('noiseonly', {}), ('sync_nonoise', {}),
        ('chaos_matched', dict(chaos_phase_max=s_star * np.pi / 8, chaos_amp_halfwidth=s_star * 0.2))]
for kind, kw in arms:
    allp = {m: [] for m in MODELS}
    for r in range(R_SMALL):
        p_ = run_config(kind, r, **kw)
        for m in MODELS:
            allp[m].append(p_[m])
    for m in MODELS:
        avg = np.mean(allp[m], axis=0)
        e_aug = Y_TRUE - avg
        e_b = Y_TRUE - np.array(base_preds[m])
        dm, p = pc.dm_test_hln(e_aug, e_b)
        e_sync = Y_TRUE - seedavg_preds[('sync', m)]
        dm_s, p_s = pc.dm_test_hln(e_sync, e_aug)
        rows.append(dict(Arm=kind, Model=m, RMSE_seedavg=rmse(Y_TRUE, avg),
                         DM_vs_base=dm, p_vs_base=p, DM_sync_vs_this=dm_s, p_sync_vs_this=p_s))
    log(f"   {kind} xong")
df_e4d = pd.DataFrame(rows)
df_e4d.loc[len(df_e4d)] = dict(Arm='_calibration', Model=f's*={s_star:.3f}',
                               RMSE_seedavg=achieved, DM_vs_base=target_dev,
                               p_vs_base=np.nan, DM_sync_vs_this=np.nan, p_sync_vs_this=np.nan)
df_e4d.to_csv(f"{OUT}/E4d_mechanism.csv", index=False)
log("   E4d:\n" + df_e4d.round(4).to_string(index=False))

# =====================================================================
# E4f — SECOND TARGET: WPSFD49207 (PPI finished goods)
# =====================================================================
log("E4f: second target WPSFD49207 ...")
T2 = 'WPSFD49207'
LAGS2, CORE2, Y2, YN2 = target_setup(T2)
log(f"   lags ({T2}): {LAGS2}")
rows = []
b2 = run_config('baseline', 0, target=T2, lags=LAGS2, core=CORE2)
base2 = {m: rmse(Y2, b2[m]) for m in MODELS}
for kind in ['chaos', 'warper', 'sync']:
    allp = {m: [] for m in MODELS}
    per_stream = {m: [] for m in MODELS}
    for r in range(R_SMALL):
        p_ = run_config(kind, r, target=T2, lags=LAGS2, core=CORE2)
        for m in MODELS:
            allp[m].append(p_[m]); per_stream[m].append(rmse(Y2, p_[m]))
    for m in MODELS:
        avg = np.mean(allp[m], axis=0)
        e_aug = Y2 - avg
        e_b = Y2 - np.array(b2[m])
        dm, p = pc.dm_test_hln(e_aug, e_b)
        rows.append(dict(Target=T2, Scenario=kind, Model=m, RMSE_seedavg=rmse(Y2, avg),
                         RMSE_sd=float(np.std(per_stream[m])), RMSE_baseline=base2[m],
                         DM_vs_base=dm, p_DM=p))
    log(f"   {kind} xong")
df_e4f = pd.DataFrame(rows)
df_e4f.to_csv(f"{OUT}/E4f_second_target.csv", index=False)
log("   E4f:\n" + df_e4f.round(4).to_string(index=False))

log("PHASE B HOAN TAT.")
