# -*- coding: utf-8 -*-
"""Sinh Fourier_Hamilton_v2.ipynb (thiết kế CUỐI: real-time Hamilton + E1/E2/E3)."""
import nbformat as nbf
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

core_src = open(os.path.join(HERE, 'pipeline_core.py'), encoding='utf-8').read()
core_body = core_src.split('"""', 2)[2].lstrip('\n')

nb = nbf.v4.new_notebook()
C = []

C.append(nbf.v4.new_markdown_cell("""# Fourier CPI — Pipeline v2 (Phase A hoàn thiện)

**Thay đổi so với v1 (`Fourier_Hamilton.ipynb`):**

| # | Thay đổi | Lý do |
|---|---|---|
| A1 | Thêm **Time-Warper** (co giãn trục tần số β, nội suy spline) | Spec gốc thiếu trong code |
| A3 | **Rolling-origin** 60 origins (4/2021–3/2026) thay vì 1 cửa sổ 12 tháng | Tashman (2000); khắc phục low power |
| A4 | **Diebold-Mariano + hiệu chỉnh HLN** | DM (1995); HLN (1997) |
| A5 | Benchmarks: Naive RW, **Atkeson-Ohanian (2001)**, **ARIMA** (BIC) | Chuẩn journal |
| A6 | **Modeling-space ablation**: log-level / Δlog / Hamilton cycle | "Vì sao phải decompose?" |
| A7/A8 | **Sensitivity**: cường độ (mild/strong) × volume (1x/3x/5x) | Tách confound type/intensity/volume |
| A9 | Kiểm tra số học bảo toàn cross-correlation (chứng minh: Phụ lục A) | DA-1 #5 |
| **F4** | **Hamilton REAL-TIME**: refit hệ số tại mỗi origin (loại coefficient leakage của full-sample filter) | Phát hiện Phase A |
| **F5** | Với h=1: trend_t **tính trực tiếp** từ y_{t-6..t-9} — KHÔNG extrapolate | Phát hiện Phase A (extrapolation làm RMSE nổ ~5.x) |
| **E1** | Augmentation trong **Δlog space** (không gian cạnh tranh nhất ở h=1) | Mở rộng |
| **E2** | **h=6 filter-horizon-matched**: trend_{t+6}=f(y_t..y_{t-3}) quan sát đầy đủ | Insight: Hamilton filter được THIẾT KẾ cho horizon h |
| **E3** | **Data-scarce regime**: Δlog, train window 120 tháng | Kết quả vàng: sync/mild/5x thắng có ý nghĩa (p≤0.0055) |
| Fix | seed tường minh (v1 comment-out seed); Theil U1→**U2**; XGB lr 0.01→0.05, n=300 | Reproducibility |

**Kết quả chính** (xem `research/05_PhaseA_Experiment_Report.md`): augmentation giúp ⇔ (data-scarce ∨ model sai khớp) ∧ cường độ nhẹ; ở E3 thứ tự RMSE đúng theo mức bảo toàn nhân quả: Sync < Warper < Chaos < Baseline."""))

C.append(nbf.v4.new_code_cell("""# Cài thư viện nếu thiếu (Colab)
import importlib, subprocess, sys
for pkg in ['quantecon', 'arch', 'xgboost', 'statsmodels', 'sklearn', 'scipy']:
    name = 'scikit-learn' if pkg == 'sklearn' else pkg
    try:
        importlib.import_module(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', name])
print('OK')"""))

C.append(nbf.v4.new_markdown_cell("""## Module lõi
Hamilton decompose (full-sample **và real-time**), kiểm định dừng (ADF/PP/DF-GLS/KPSS),
chọn lag (CCF/PACF → SBIC stepwise), augmentation 3 kịch bản (FFT→perturb→IFFT),
feature engineering (stitching), metrics (U2), DM-HLN test, kiểm tra cross-correlation."""))

C.append(nbf.v4.new_code_cell(core_body))

C.append(nbf.v4.new_markdown_cell("""## Bước 1–2 — Load, Hamilton filter (h=6, p=4), kiểm định tính dừng benchmark"""))

C.append(nbf.v4.new_code_cell("""import os, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import statsmodels.api as sm
warnings.filterwarnings('ignore')

CANDIDATE_PATHS = [
    'CPI_Features_data_Final.csv',
    '../CPI_Features_data_Final.csv',
    '/content/drive/MyDrive/AI_Data/Fourier_Paper/Dataset/CPI_Features_data_Final.csv',
]
CSV = next(p for p in CANDIDATE_PATHS if os.path.exists(p))
print('Dataset:', CSV)

D = load_and_decompose(CSV)
df_stat, trends, dates = D['df_stationary'], D['trends'], D['dates_valid']
df_raw, df_log = D['df_raw'], D['df_log']
N_total = len(df_stat)
RAW_OFFSET = len(df_log) - N_total
TEST_SIZE, N_OOS, N_SEEDS, H_FC = 12, 60, 10, 6
print(f'df_stationary: {df_stat.shape} | {dates.iloc[0].date()} -> {dates.iloc[-1].date()}')

rep = stationarity_battery(df_stat)
print('Consensus >= 3/4:', int((rep["consensus"] >= 3).sum()), '/ 13 — audit_pass =', audit_pass(rep))
rep.round(4)"""))

C.append(nbf.v4.new_markdown_cell("""## Bước 3 — Chọn lag tự động (CCF top-3 + PACF → SBIC forward stepwise)

Ba bộ lag trên ba cửa sổ KHÁC NHAU (tránh lookahead):
- `lags_fw`: train fixed-window (đến 3/2025) — so sánh với v1
- `lags_ro`: PRE-OOS (trước 4/2021), trên cycle **real-time** — cho rolling-origin
- `lags_e1`: PRE-OOS, trên **Δlog** — cho E1/E3"""))

C.append(nbf.v4.new_code_cell("""df_train_fw = df_stat.iloc[:-TEST_SIZE]
df_test_fw = df_stat.iloc[-TEST_SIZE:]
trends_train_fw = trends.iloc[:-TEST_SIZE]
pre_raw_end = RAW_OFFSET + N_total - N_OOS

lags_fw = sbic_stepwise(df_train_fw, candidate_lags(df_train_fw))
cyc_pre, _ = realtime_stationary_panel(df_log.iloc[:pre_raw_end], list(df_log.columns))
lags_ro = sbic_stepwise(cyc_pre, candidate_lags(cyc_pre))
df_dlog_full = df_log.diff()
pre_dlog = df_dlog_full.iloc[1:pre_raw_end].reset_index(drop=True)
lags_e1 = sbic_stepwise(pre_dlog, candidate_lags(pre_dlog))

print('lags_fw (Hamilton cycle, full-sample filter):', lags_fw)
print('lags_ro (Hamilton cycle, real-time, pre-OOS):', lags_ro)
print('lags_e1 (dlog, pre-OOS):', lags_e1)
core_ro = sorted(set(list(lags_ro.keys()) + [TARGET]))
core_e1 = sorted(set(list(lags_e1.keys()) + [TARGET]))"""))

C.append(nbf.v4.new_code_cell("""# Trực quan: PACF + CCF (trên train fixed-window)
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.tsa.stattools import ccf as _ccf

fig = plot_pacf(df_train_fw[TARGET].dropna(), lags=24, method='ywm', alpha=0.05)
plt.title('PACF — CPIAUCSL (cycle, train)'); plt.tight_layout(); plt.show()

exo = [c for c in df_train_fw.columns if c != TARGET]
fig, axes = plt.subplots(4, 3, figsize=(16, 12)); axes = axes.flatten()
y_t = df_train_fw[TARGET].dropna().values
thr = 1.96 / np.sqrt(len(df_train_fw))
for i, col in enumerate(exo):
    cc = _ccf(y_t, df_train_fw[col].dropna().values)[1:25]
    axes[i].bar(range(1, 25), cc, color='steelblue', width=0.5)
    axes[i].axhline(thr, ls='--', c='r', lw=1); axes[i].axhline(-thr, ls='--', c='r', lw=1)
    axes[i].axhline(0, c='k', lw=1); axes[i].set_title(f'CCF: CPI & {col}', fontsize=10)
plt.suptitle('Tương quan chéo với CPIAUCSL (lags 1-24)', fontsize=14)
plt.tight_layout(); plt.show()"""))

C.append(nbf.v4.new_markdown_cell("""## Bước 4 — Augmentation 3 kịch bản (minh họa) + Bước 5 audit + A9

| Kịch bản | Thao tác dải BC (18–96 tháng) | Nhân quả |
|---|---|---|
| Chaos | α_k, Δθ_k ngẫu nhiên TỪNG tần số | PHÁ VỠ lead-lag (negative control) |
| Time-Warper | co giãn trục tần số β (spline) + scalar α | bảo toàn TỶ LỆ lead-lag, đổi tempo |
| Synchronizer | MỘT α, MỘT Δθ cho cả dải, chung mọi biến | bảo toàn CHÍNH XÁC cross-spectrum (Phụ lục A) |

Dải noise (<18 tháng): xáo trộn pha đồng bộ (chung 1 hoán vị cho mọi biến)."""))

C.append(nbf.v4.new_code_cell("""demo = {s: augment(df_train_fw[core_ro], s, 'strong', np.random.default_rng(MASTER_SEED + i))
        for i, s in enumerate(['chaos', 'warper', 'sync'])}

plt.figure(figsize=(15, 6))
L = 80
plt.plot(df_train_fw[TARGET].iloc[-L:].values, label='Gốc (Baseline)', c='k', lw=2.5)
plt.plot(demo['chaos'][TARGET].iloc[-L:].values, label='Chaos', c='r', ls='--', alpha=.7)
plt.plot(demo['warper'][TARGET].iloc[-L:].values, label='Time-Warper', c='g', ls=':', lw=2)
plt.plot(demo['sync'][TARGET].iloc[-L:].values, label='Synchronizer', c='b', ls='-.', lw=2)
plt.title('Minh họa các kịch bản trên chu kỳ CPIAUCSL (80 tháng cuối train)', fontweight='bold')
plt.legend(); plt.grid(alpha=.4); plt.tight_layout(); plt.show()

for s in ['chaos', 'warper', 'sync']:
    r = stationarity_battery(demo[s])
    print(f'{s:8s}: audit_pass = {audit_pass(r)} | consensus>=3: {int((r["consensus"]>=3).sum())}/{len(r)}')

print('\\nA9 — sai lệch cross-correlation TOÀN CHUỖI (lag -12..12) vs gốc:')
for s in ['sync', 'warper', 'chaos']:
    mx, mn = cross_corr_preservation(df_train_fw[core_ro], demo[s])
    print(f'  {s:8s}: max|Δρ| = {mx:.4f} | mean|Δρ| = {mn:.4f}')
print('(Kiểm tra band-filtered — sai lệch NỘI DẢI BC: sync ~0.014, warper ~0.026, chaos ~0.206;')
print(' xem research/04_Appendix_CrossSpectrum_Proof.md và phase_a/results/P6c_*.csv)')"""))

C.append(nbf.v4.new_markdown_cell("""## Helpers ML chung"""))

C.append(nbf.v4.new_code_cell("""def get_models():
    return {
        'LinearReg': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1),
    }
MODELS = list(get_models().keys())

def trend_extrapolate(trend_series, n_ahead, lookback=30):
    last = trend_series.iloc[-lookback:].values
    lr = LinearRegression().fit(np.arange(lookback).reshape(-1, 1), last)
    return lr.predict(np.arange(lookback, lookback + n_ahead).reshape(-1, 1))

def build_train_matrix(panel, lags, scenario, intensity, n_copies, seed, core_cols):
    X0, y0 = make_features(panel, lags)
    if scenario == 'baseline' or n_copies == 0:
        return X0, y0
    Xs, ys = [X0], [y0]
    rng = np.random.default_rng(seed)
    for _ in range(n_copies):
        df_aug = augment(panel[core_cols], scenario, intensity=intensity, rng=rng)
        Xa, ya = make_features(df_aug, lags)
        Xs.append(Xa); ys.append(ya)
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)

def eval_block(errors_dict, y_true, e_naive, label, benchmarks=None):
    rows = []
    for (scen, mname), e in errors_dict.items():
        e = np.array(e)
        m = metrics(y_true, y_true - e, y_true - e_naive)
        if scen != 'baseline':
            dm, pv = dm_test_hln(e, np.array(errors_dict[('baseline', mname)]))
        else:
            dm, pv = np.nan, np.nan
        dm_n, pv_n = dm_test_hln(e, e_naive)
        rows.append(dict(Eval=label, Model=mname, Scenario=scen, **m,
                         DM_vs_baseline=dm, p_vs_baseline=pv, DM_vs_naive=dm_n, p_vs_naive=pv_n))
    if benchmarks:
        for nm, e_b in benchmarks.items():
            rows.append(dict(Eval=label, Model=nm, Scenario='benchmark',
                             **metrics(y_true, y_true - np.asarray(e_b), y_true - e_naive),
                             DM_vs_baseline=np.nan, p_vs_baseline=np.nan,
                             DM_vs_naive=np.nan, p_vs_naive=np.nan))
    return pd.DataFrame(rows)

oos_range = list(range(N_total - N_OOS, N_total))
y_true_ro = np.array([df_raw[TARGET].iloc[RAW_OFFSET + t] for t in oos_range])
y_naive1 = np.array([df_raw[TARGET].iloc[RAW_OFFSET + t - 1] for t in oos_range])
y_naive6 = np.array([df_raw[TARGET].iloc[RAW_OFFSET + t - H_FC] for t in oos_range])
e_naive1 = y_true_ro - y_naive1
oos_dates = [dates.iloc[t] for t in oos_range]
print('OOS:', oos_dates[0].date(), '->', oos_dates[-1].date())"""))

C.append(nbf.v4.new_markdown_cell("""## Bước 7a — Fixed-window 12 tháng cuối, multi-seed (đối chiếu v1)

⚠️ Lưu ý: khối này dùng filter **full-sample** + trend extrapolation đúng như v1 — để đối chiếu.
Nó CHỊU coefficient leakage và rơi vào giai đoạn test "hiền" (4/2025–3/2026) — kết quả flattering.
Đánh giá chính của paper là rolling-origin real-time (các khối sau)."""))

C.append(nbf.v4.new_code_cell("""X_test_fw, _ = make_test_features(df_train_fw, df_test_fw, lags_fw)
y_true_fw = df_raw[TARGET].iloc[-TEST_SIZE:].values
trend_fc_fw = trend_extrapolate(trends_train_fw[TARGET], TEST_SIZE)
y_naive_fw = df_raw[TARGET].iloc[-TEST_SIZE-1:-1].values
core_fw = sorted(set(list(lags_fw.keys()) + [TARGET]))

rows = []
for scen in ['baseline', 'chaos', 'warper', 'sync']:
    seeds = [MASTER_SEED] if scen == 'baseline' else [MASTER_SEED + k for k in range(N_SEEDS)]
    for seed in seeds:
        Xtr, ytr = build_train_matrix(df_train_fw, lags_fw, scen, 'strong', 1, seed, core_fw)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = np.exp(model.predict(X_test_fw) + trend_fc_fw)
            rows.append(dict(Model=mname, Scenario=scen, Seed=seed,
                             **metrics(y_true_fw, yp, y_naive_fw)))
df_p2 = pd.DataFrame(rows)
df_p2.groupby(['Model', 'Scenario']).agg(
    RMSE_mean=('RMSE', 'mean'), RMSE_std=('RMSE', 'std'),
    MAE_mean=('MAE', 'mean'), U2_mean=('TheilU2', 'mean')).round(4)"""))

C.append(nbf.v4.new_markdown_cell("""## Bước 7b — Rolling-origin REAL-TIME (60 origins, h=1, Hamilton space)

Tại mỗi origin t: refit Hamilton trên log-data đến t-1 (`hamilton_realtime`, khớp quantecon 1e-10);
trend_t tính TRỰC TIẾP từ y_{t-6..t-9}; augmentation tái sinh (seed=42000+t); DM+HLN vs baseline."""))

C.append(nbf.v4.new_code_cell("""need_cols = sorted(set(core_ro + [TARGET]))
panels = {}
for t in oos_range:
    df_cyc, trend_next = realtime_stationary_panel(df_log.iloc[:RAW_OFFSET + t], need_cols)
    panels[t] = (df_cyc, trend_next[TARGET])

scen_list = ['baseline', 'chaos', 'warper', 'sync']
err_ro = {(s, m): [] for s in scen_list for m in MODELS}
preds_ro = {(s, m): [] for s in scen_list for m in MODELS}
t0 = time.time()
for j, t in enumerate(oos_range):
    df_cyc, trend_next = panels[t]
    placeholder = pd.DataFrame({c: [0.0] for c in df_cyc.columns})
    X_te, _ = make_test_features(df_cyc, placeholder, lags_ro)
    for scen in scen_list:
        Xtr, ytr = build_train_matrix(df_cyc, lags_ro, scen, 'strong', 1,
                                      MASTER_SEED * 1000 + t, core_ro)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(model.predict(X_te)[0] + trend_next))
            preds_ro[(scen, mname)].append(yp)
            err_ro[(scen, mname)].append(y_true_ro[j] - yp)
    if (j + 1) % 20 == 0:
        print(f'origin {j+1}/{N_OOS} ({time.time()-t0:.0f}s)')

# Benchmarks: AO + ARIMA (BIC pre-OOS)
log_cpi = df_log[TARGET]
best_order, best_bic = None, np.inf
for p_ in range(4):
    for q_ in range(4):
        try:
            r = sm.tsa.SARIMAX(log_cpi.iloc[:pre_raw_end], order=(p_, 1, q_), trend='c').fit(disp=False)
            if r.bic < best_bic:
                best_bic, best_order = r.bic, (p_, 1, q_)
        except Exception:
            pass
print('ARIMA order:', best_order)
ao_p, ar_p = [], []
for t in oos_range:
    hist = log_cpi.iloc[:RAW_OFFSET + t]
    ao_p.append(np.exp(hist.iloc[-1] + hist.diff().dropna().iloc[-12:].mean()))
    ar_p.append(float(np.exp(sm.tsa.SARIMAX(hist, order=best_order, trend='c')
                             .fit(disp=False).forecast(1).iloc[0])))
bench1 = {'NaiveRW': e_naive1, 'AtkesonOhanian': y_true_ro - np.array(ao_p),
          'ARIMA': y_true_ro - np.array(ar_p)}
df_p3 = eval_block(err_ro, y_true_ro, e_naive1, 'P3rt_hamilton_h1', benchmarks=bench1)
df_p3.round(4).sort_values(['Scenario', 'Model'])"""))

C.append(nbf.v4.new_markdown_cell("""## Bước 7c — Modeling-space ablation (rolling-origin, baseline)

(a) log-level trực tiếp — trees sụp đổ (không ngoại suy: Januschowski et al. 2022);
(b) Δlog — benchmark chuẩn; (c) Hamilton real-time — lấy từ 7b."""))

C.append(nbf.v4.new_code_cell("""df_loglevel = df_log.iloc[RAW_OFFSET:].reset_index(drop=True)
df_dlog = df_dlog_full.iloc[RAW_OFFSET:].reset_index(drop=True)

rows = []
for mname in MODELS:   # (c) hamilton real-time tu 7b
    e = np.array(err_ro[('baseline', mname)])
    rows.append(dict(Space='hamilton_rt', Model=mname, **metrics(y_true_ro, y_true_ro - e, y_naive1)))

for space, df_sp in [('loglevel', df_loglevel), ('dlog', df_dlog)]:
    pre = df_sp.iloc[:N_total - N_OOS]
    lags_sp = sbic_stepwise(pre, candidate_lags(pre))
    errs = {m: [] for m in MODELS}
    for t in oos_range:
        df_tr, df_te = df_sp.iloc[:t], df_sp.iloc[t:t + 1]
        X_te, _ = make_test_features(df_tr, df_te, lags_sp)
        Xtr, ytr = make_features(df_tr, lags_sp)
        y_t = df_raw[TARGET].iloc[RAW_OFFSET + t]
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            raw_pred = model.predict(X_te)[0]
            if space == 'loglevel':
                yp = np.exp(raw_pred)
            else:
                yp = np.exp(df_log[TARGET].iloc[RAW_OFFSET + t - 1] + raw_pred)
            errs[mname].append(y_t - yp)
    for mname, e in errs.items():
        rows.append(dict(Space=space, Model=mname, **metrics(y_true_ro, y_true_ro - np.array(e), y_naive1)))
df_p4 = pd.DataFrame(rows).round(4)
df_p4.pivot_table(index='Model', columns='Space', values='RMSE')"""))

C.append(nbf.v4.new_markdown_cell("""## E1 — Augmentation trong Δlog space (h=1, full history)"""))

C.append(nbf.v4.new_code_cell("""err_e1 = {(s, m): [] for s in scen_list for m in MODELS}
for j, t in enumerate(oos_range):
    raw_t = RAW_OFFSET + t
    panel = df_dlog_full.iloc[1:raw_t].reset_index(drop=True)
    placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
    X_te, _ = make_test_features(panel, placeholder, lags_e1)
    anchor = df_log[TARGET].iloc[raw_t - 1]
    for scen in scen_list:
        Xtr, ytr = build_train_matrix(panel, lags_e1, scen, 'strong', 1,
                                      MASTER_SEED * 1000 + t, core_e1)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(anchor + model.predict(X_te)[0]))
            err_e1[(scen, mname)].append(y_true_ro[j] - yp)
df_e1 = eval_block(err_e1, y_true_ro, e_naive1, 'E1_dlog_h1')
df_e1.round(4)"""))

C.append(nbf.v4.new_markdown_cell("""## E2 — h=6 direct, FILTER-HORIZON-MATCHED

Insight: Hamilton filter h=6 nghĩa là trend_{t} = ĉ + Σb̂ᵢ·y_{t-6-i} — khi dự báo 6 tháng trước thời điểm t,
mọi regressor ĐÃ quan sát được → trend chính xác, không extrapolate. Đây là cách dùng filter ĐÚNG THIẾT KẾ.
Lags ứng viên ≥ 6 (thông tin đến t-6)."""))

C.append(nbf.v4.new_code_cell("""def candidate_lags_minlag(df_train, min_lag, max_lags=24, top_k=3):
    c = candidate_lags(df_train, max_lags=max_lags, top_k=top_k)
    out = {}
    for v, lags in c.items():
        keep = [l for l in lags if l >= min_lag]
        if keep:
            out[v] = keep
    if TARGET not in out:
        out[TARGET] = [min_lag]
    return out

hist_pre6 = df_log.iloc[:pre_raw_end - H_FC + 1]
cyc_pre6, _ = realtime_stationary_panel(hist_pre6, list(df_log.columns))
lags_e2 = sbic_stepwise(cyc_pre6, candidate_lags_minlag(cyc_pre6, H_FC))
core_e2 = sorted(set(list(lags_e2.keys()) + [TARGET]))
print('lags E2 (cycle, >=6):', lags_e2)

err_e2 = {(s, m): [] for s in scen_list for m in MODELS}
for j, t in enumerate(oos_range):
    raw_t = RAW_OFFSET + t
    hist = df_log.iloc[:raw_t - H_FC + 1]          # thong tin den t-6
    cyc_panel, trend_t = {}, None
    for c in sorted(set(core_e2 + [TARGET])):
        cycle, beta, _ = hamilton_realtime(hist[c].values)
        cyc_panel[c] = cycle
        if c == TARGET:
            y_ = hist[TARGET].values
            x_t = np.concatenate([[1.0], [y_[len(y_) - 1 - i] for i in range(P_HAMILTON)]])
            trend_t = float(x_t @ beta)
    cyc_panel = pd.DataFrame(cyc_panel)
    placeholder = pd.DataFrame({c: [0.0] for c in cyc_panel.columns})
    stitch = pd.concat([cyc_panel] + [placeholder] * H_FC, ignore_index=True)
    Xf, _ = make_features(stitch, lags_e2)
    X_te = Xf.iloc[[-1]]
    for scen in scen_list:
        Xtr, ytr = build_train_matrix(cyc_panel, lags_e2, scen, 'strong', 1,
                                      MASTER_SEED * 1000 + t, core_e2)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(model.predict(X_te)[0] + trend_t))
            err_e2[(scen, mname)].append(y_true_ro[j] - yp)

# Benchmarks h=6
ao6, ar6 = [], []
for t in oos_range:
    hist = log_cpi.iloc[:RAW_OFFSET + t - H_FC + 1]
    ao6.append(np.exp(hist.iloc[-1] + H_FC * hist.diff().dropna().iloc[-12:].mean()))
    ar6.append(float(np.exp(sm.tsa.SARIMAX(hist, order=best_order, trend='c')
                            .fit(disp=False).forecast(H_FC).iloc[-1])))
bench6 = {'NaiveRW6': y_true_ro - y_naive6, 'AO6': y_true_ro - np.array(ao6),
          'ARIMA6': y_true_ro - np.array(ar6)}
df_e2 = eval_block(err_e2, y_true_ro, y_true_ro - y_naive6, 'E2_hamilton_h6', benchmarks=bench6)
df_e2.round(4)"""))

C.append(nbf.v4.new_markdown_cell("""## E3 — Data-scarce regime (Δlog, train window 120 tháng) — KẾT QUẢ VÀNG

Literature (Bandara 2021; Semenoglou 2023) dự đoán augmentation giúp mạnh nhất khi thiếu dữ liệu.
Grid: {chaos, warper, sync} × {mild, strong} × {1x, 5x}."""))

C.append(nbf.v4.new_code_cell("""TRAIN_WIN = 120
configs = [('baseline', None, 0)] + [(s, i, v) for s in ['chaos', 'warper', 'sync']
                                     for i in ['mild', 'strong'] for v in [1, 5]]
rows = []
err_e3_base = {}
for scen, inten, vol in configs:
    errs = {m: [] for m in MODELS}
    for j, t in enumerate(oos_range):
        raw_t = RAW_OFFSET + t
        panel = df_dlog_full.iloc[max(1, raw_t - TRAIN_WIN):raw_t].reset_index(drop=True)
        placeholder = pd.DataFrame({c: [0.0] for c in panel.columns})
        X_te, _ = make_test_features(panel, placeholder, lags_e1)
        anchor = df_log[TARGET].iloc[raw_t - 1]
        Xtr, ytr = build_train_matrix(panel, lags_e1, scen, inten or 'mild', vol,
                                      MASTER_SEED * 1000 + t, core_e1)
        for mname, model in get_models().items():
            model.fit(Xtr, ytr)
            yp = float(np.exp(anchor + model.predict(X_te)[0]))
            errs[mname].append(y_true_ro[j] - yp)
    if scen == 'baseline':
        err_e3_base = {m: np.array(e) for m, e in errs.items()}
    for mname, e in errs.items():
        e = np.array(e)
        m = metrics(y_true_ro, y_true_ro - e, y_naive1)
        if scen != 'baseline':
            dm, pv = dm_test_hln(e, err_e3_base[mname])
        else:
            dm, pv = np.nan, np.nan
        rows.append(dict(Scenario=scen, Intensity=inten, Volume=vol, Model=mname, **m,
                         DM_vs_baseline=dm, p_vs_baseline=pv))
df_e3 = pd.DataFrame(rows).round(4)
df_e3.pivot_table(index=['Scenario', 'Intensity', 'Volume'], columns='Model', values='RMSE')"""))

C.append(nbf.v4.new_markdown_cell("""## Trực quan hóa tổng hợp"""))

C.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(17, 6))

# (1) E3: RMSE theo kich ban (mild, vol5) — thu tu nhan qua
ax = axes[0]
sub = df_e3[((df_e3.Intensity == 'mild') & (df_e3.Volume == 5)) | (df_e3.Scenario == 'baseline')]
piv = sub.pivot_table(index='Model', columns='Scenario', values='RMSE')
piv = piv[[c for c in ['baseline', 'chaos', 'warper', 'sync'] if c in piv.columns]]
piv.plot(kind='bar', ax=ax, color=['gray', 'red', 'green', 'blue'], alpha=.85)
ax.axhline(np.sqrt(np.mean((y_true_ro - np.array(ar_p))**2)), ls='--', c='purple',
           lw=1.5, label='ARIMA (full history)')
ax.set_title('E3 (data-scarce 120 thang, mild/5x):\\nSync < Warper < Chaos < Baseline', fontweight='bold')
ax.legend(); ax.grid(alpha=.4, axis='y'); ax.tick_params(axis='x', rotation=0)
ax.set_ylabel('RMSE (thang CPI goc, rolling-origin 60)')

# (2) Du bao 12 thang cuoi — Hamilton rolling-origin (model tot nhat)
ax = axes[1]
x = [d.strftime('%Y-%m') for d in oos_dates[-12:]]
best_model = 'LinearReg'
ax.plot(x, y_true_ro[-12:], 'k-o', lw=2.5, label='Ground Truth')
for scen, c, ls in [('baseline', 'gray', '--'), ('chaos', 'r', ':'), ('warper', 'g', ':'), ('sync', 'b', '-.')]:
    ax.plot(x, preds_ro[(scen, best_model)][-12:], c=c, ls=ls, marker='s', ms=4, label=scen)
ax.set_title(f'Hamilton h=1 real-time, 12 thang cuoi — {best_model}', fontweight='bold')
ax.legend(); ax.grid(alpha=.4); ax.tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.show()"""))

C.append(nbf.v4.new_markdown_cell("""## Kết luận Phase A

1. **Modeling space quyết định trước tiên**: Δlog ≫ Hamilton-cycle ≫ log-level cho tabular ML ở h=1.
   Hamilton h=6 dùng cho h=1 là sai khớp horizon; filter-horizon-matched (E2) thắng naive6 áp đảo nhưng vẫn thua ARIMA6.
2. **Đánh giá phải real-time**: full-sample filter + trend extrapolation + fixed window thổi phồng hiệu năng
   (RMSE 1.14 ảo → 1.99 thật). Đây là một đóng góp phương pháp luận của bài báo.
3. **Augmentation giúp khi nào?** (RQ chính):
   - Pipeline sai khớp (Hamilton h=1): giúp nhất quán (mild chaos p≈0.003-0.025)
   - Pipeline mạnh + đủ dữ liệu (E1): trung tính
   - **Pipeline mạnh + thiếu dữ liệu (E3): giúp mạnh — sync/mild/5x: p=0.0025 (LR), 0.0055 (XGB), 0.047 (RF);
     XGBoost 120 tháng + augmentation (0.779) vượt ARIMA full-history (0.790)**
   - Thứ tự lợi ích đúng theo mức bảo toàn nhân quả (nonlinear models): **Sync < Warper < Chaos < Baseline**
   - Cường độ: **mild ≫ strong** (khớp Dominant Shuffle, ICLR 2025)
4. **A9**: Synchronizer bảo toàn cross-correlation nội dải BC (mean |Δρ| = 0.014) — khớp chứng minh giải tích."""))

nb['cells'] = C
nb['metadata']['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nb['metadata']['language_info'] = {'name': 'python', 'version': '3.11'}

out_path = os.path.join(ROOT, 'Fourier_Hamilton_v2.ipynb')
with open(out_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('Đã sinh:', out_path, '| cells:', len(C))
