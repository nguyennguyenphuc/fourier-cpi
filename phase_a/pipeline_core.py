# -*- coding: utf-8 -*-
"""
Phase A — Core pipeline module cho nghiên cứu Fourier CPI.
Tái cấu trúc từ Fourier_Hamilton.ipynb + bổ sung A1-A9:
  A1 Time-Warper, A2 one-step-ahead (documented), A3 rolling-origin,
  A4 DM+HLN, A5 benchmarks, A6 modeling-space ablation,
  A7 sensitivity (intensity x volume), A8 mild-intensity, A9 cross-spectrum check.
Reproducibility: mọi randomness đi qua numpy Generator có seed tường minh.
"""
import numpy as np
import pandas as pd
import quantecon as qe
import statsmodels.api as sm
from scipy.fft import fft, ifft, fftfreq
from scipy.interpolate import CubicSpline
from scipy import stats
from statsmodels.tsa.stattools import ccf, pacf
from arch.unitroot import ADF, KPSS, DFGLS, PhillipsPerron

# =====================================================================
# CẤU HÌNH
# =====================================================================
LOG_COLUMNS = ['CPIAUCSL', 'M2SL', 'TWEXAFEGSMTHx', 'WPSFD49207',
               'WPSID61', 'OILPRICEx', 'PPICMM', 'CES2000000008', 'PERMIT']
LEVEL_COLUMNS = ['FEDFUNDS', 'UNRATE', 'CUMFNS', 'UMCSENTx']
TARGET = 'CPIAUCSL'
H_HAMILTON, P_HAMILTON = 6, 4
BC_LOW, BC_HIGH = 18, 96          # dải business cycle (tháng) — Baxter & King (1999)
MASTER_SEED = 42

# Cường độ augmentation (A7/A8)
INTENSITY = {
    'mild':   dict(amp_lo=0.8, amp_hi=1.2, phase_sd=0.25, chaos_phase=np.pi / 8,  warp_lo=0.95, warp_hi=1.05),
    'strong': dict(amp_lo=0.5, amp_hi=3.0, phase_sd=0.50, chaos_phase=np.pi,      warp_lo=0.85, warp_hi=1.15),
}

# =====================================================================
# BƯỚC 1: LOAD + LOG TRANSFORM + HAMILTON FILTER
# =====================================================================
def load_and_decompose(csv_path):
    df_raw = pd.read_csv(csv_path)
    date_col = 'sasdate' if 'sasdate' in df_raw.columns else 'Date'
    dates = pd.to_datetime(df_raw[date_col])
    df_features = df_raw.drop(columns=[date_col])

    df_transformed = df_features.copy()
    for col in LOG_COLUMNS:
        df_transformed[col] = np.log(df_transformed[col])

    cycles, trends = {}, {}
    for col in df_transformed.columns:
        cycle, trend = qe.hamilton_filter(df_transformed[col].values, h=H_HAMILTON, p=P_HAMILTON)
        cycles[col], trends[col] = cycle, trend

    df_stationary = pd.DataFrame(cycles).dropna().reset_index(drop=True)
    trends_valid = pd.DataFrame(trends).dropna().reset_index(drop=True)
    n_drop = len(df_transformed) - len(df_stationary)
    dates_valid = dates.iloc[n_drop:].reset_index(drop=True)
    return dict(df_raw=df_features, df_log=df_transformed, dates=dates,
                df_stationary=df_stationary, trends=trends_valid, dates_valid=dates_valid)

# =====================================================================
# BƯỚC 2/5: KIỂM ĐỊNH TÍNH DỪNG (ADF / PP / DF-GLS / KPSS)
# =====================================================================
def stationarity_battery(df, alpha=0.05):
    rows = []
    for col in df.columns:
        s = df[col].dropna().values
        r = {'Feature': col}
        try:
            r['ADF_p'] = ADF(s, trend='c').pvalue
        except Exception:
            r['ADF_p'] = np.nan
        try:
            r['PP_p'] = PhillipsPerron(s, trend='c').pvalue
        except Exception:
            r['PP_p'] = np.nan
        try:
            r['DFGLS_p'] = DFGLS(s, trend='c').pvalue
        except Exception:
            r['DFGLS_p'] = np.nan
        try:
            r['KPSS_p'] = KPSS(s, trend='c').pvalue
        except Exception:
            r['KPSS_p'] = np.nan
        r['ADF_ok'] = r['ADF_p'] < alpha
        r['PP_ok'] = r['PP_p'] < alpha
        r['DFGLS_ok'] = r['DFGLS_p'] < alpha
        r['KPSS_ok'] = r['KPSS_p'] > alpha
        r['consensus'] = sum([r['ADF_ok'], r['PP_ok'], r['DFGLS_ok'], r['KPSS_ok']])
        rows.append(r)
    return pd.DataFrame(rows).set_index('Feature')

def audit_pass(report):
    """ĐẠT nếu ADF+PP+KPSS đều dừng cho mọi biến (cho phép DF-GLS thất bại cục bộ)."""
    return bool((report['ADF_ok'] & report['PP_ok'] & report['KPSS_ok']).all())

# =====================================================================
# BƯỚC 3: LỰA CHỌN LAG (CCF top-3 + PACF -> SBIC forward stepwise)
# Tự động hóa đúng quy trình gốc; chạy được trên mọi cửa sổ train (tránh lookahead).
# =====================================================================
def candidate_lags(df_train, target=TARGET, max_lags=24, top_k=3):
    cands = {}
    y = df_train[target].dropna().values
    # PACF cho target: lấy các lag vượt ngưỡng ý nghĩa, tối đa 5 lag mạnh nhất
    pv = pacf(y, nlags=max_lags, method='ywm')[1:]
    thr = 1.96 / np.sqrt(len(y))
    sig = [(i + 1, abs(v)) for i, v in enumerate(pv) if abs(v) > thr]
    sig.sort(key=lambda t: -t[1])
    cands[target] = sorted([l for l, _ in sig[:5]]) or [1]
    for col in df_train.columns:
        if col == target:
            continue
        x = df_train[col].dropna().values
        cc = ccf(y, x)[1:max_lags + 1]
        top = np.argsort(np.abs(cc))[-top_k:][::-1] + 1
        cands[col] = sorted(top.tolist())
    return cands

def sbic_stepwise(df_train, cand_dict, target=TARGET):
    df_model = pd.DataFrame({'Target': df_train[target]})
    for col, lags in cand_dict.items():
        for lag in lags:
            df_model[f"{col}_lag{lag}"] = df_train[col].shift(lag)
    df_model = df_model.dropna().reset_index(drop=True)
    y = df_model['Target']
    Xc = df_model.drop(columns=['Target'])

    best_bic = sm.OLS(y, np.ones((len(y), 1))).fit().bic
    selected, remaining = [], list(Xc.columns)
    while remaining:
        cand_best, cand_bic = None, best_bic
        for f in remaining:
            X = sm.add_constant(Xc[selected + [f]])
            b = sm.OLS(y, X).fit().bic
            if b < cand_bic:
                cand_bic, cand_best = b, f
        if cand_best is None:
            break
        selected.append(cand_best)
        remaining.remove(cand_best)
        best_bic = cand_bic

    opt = {}
    for f in selected:
        var, lag = f.rsplit('_lag', 1)
        opt.setdefault(var, []).append(int(lag))
    for v in opt:
        opt[v].sort()
    return opt

# =====================================================================
# BƯỚC 4: AUGMENTATION ĐA KỊCH BẢN (FFT -> perturb -> IFFT)
# =====================================================================
def _band_indices(N):
    freqs = fftfreq(N, d=1)
    bc_pos, noise_pos = [], []
    for i in range(1, N // 2 + 1):
        period = 1 / freqs[i]
        if BC_LOW <= period <= BC_HIGH:
            bc_pos.append(i)
        elif period < BC_LOW:
            noise_pos.append(i)
    return np.array(bc_pos), np.array(noise_pos)

def _hermitian(F, idx_pos, N):
    """Áp liên hợp phức cho nửa âm tương ứng để IFFT ra số thực."""
    for i in idx_pos:
        sym = N - i
        if sym != i and sym < N:
            F[sym] = np.conjugate(F[i])
    return F

def _noise_shuffle(F_dict, noise_pos, rng, N):
    """Xáo trộn pha đồng bộ trên dải noise: MỘT hoán vị chung cho mọi biến."""
    perm = rng.permutation(noise_pos)
    for col, F in F_dict.items():
        phases = np.angle(F).copy()
        mags = np.abs(F).copy()
        for orig, shuf in zip(noise_pos, perm):
            F[orig] = mags[orig] * np.exp(1j * phases[shuf])
        _hermitian(F, noise_pos, N)
    return F_dict

def augment(df_train_core, scenario, intensity='strong', rng=None):
    """
    Sinh MỘT bản sao augmented cho các biến core.
    scenario: 'chaos' | 'warper' | 'sync'. Chuẩn hóa Z-score fit trên chính train.
    """
    if rng is None:
        rng = np.random.default_rng(MASTER_SEED)
    P = INTENSITY[intensity]
    cols = list(df_train_core.columns)
    mu, sd = df_train_core.mean(), df_train_core.std(ddof=0)
    Z = (df_train_core - mu) / sd
    N = len(Z)
    bc_pos, noise_pos = _band_indices(N)

    F_dict = {c: fft(Z[c].values) for c in cols}

    if scenario == 'sync':
        alpha = rng.uniform(P['amp_lo'], P['amp_hi'])
        dtheta = rng.normal(0, P['phase_sd'])
        for c in cols:
            F = F_dict[c]
            F[bc_pos] = np.abs(F[bc_pos]) * alpha * np.exp(1j * (np.angle(F[bc_pos]) + dtheta))
            _hermitian(F, bc_pos, N)
    elif scenario == 'chaos':
        for c in cols:
            F = F_dict[c]
            alpha_k = rng.uniform(P['amp_lo'], P['amp_hi'], size=len(bc_pos))
            dtheta_k = rng.uniform(-P['chaos_phase'], P['chaos_phase'], size=len(bc_pos))
            F[bc_pos] = np.abs(F[bc_pos]) * alpha_k * np.exp(1j * (np.angle(F[bc_pos]) + dtheta_k))
            _hermitian(F, bc_pos, N)
    elif scenario == 'warper':
        beta = rng.uniform(P['warp_lo'], P['warp_hi'])
        alpha = rng.uniform(P['amp_lo'], P['amp_hi'])
        for c in cols:
            F = F_dict[c]
            mag = np.abs(F[bc_pos])
            # unwrap pha trên dải BC để nội suy spline trơn
            ph = np.unwrap(np.angle(F[bc_pos]))
            cs_mag = CubicSpline(bc_pos.astype(float), mag, extrapolate=True)
            cs_ph = CubicSpline(bc_pos.astype(float), ph, extrapolate=True)
            # Co giãn trục tần số: G(k) = F(k/beta) -> chu kỳ nhân beta
            src = np.clip(bc_pos / beta, bc_pos[0], bc_pos[-1])
            F[bc_pos] = cs_mag(src) * alpha * np.exp(1j * cs_ph(src))
            _hermitian(F, bc_pos, N)
    else:
        raise ValueError(scenario)

    _noise_shuffle(F_dict, noise_pos, rng, N)

    out = {c: np.real(ifft(F_dict[c])) for c in cols}
    df_aug_Z = pd.DataFrame(out, index=df_train_core.index)
    return df_aug_Z * sd + mu

# =====================================================================
# BƯỚC 6: FEATURE SPACE (sliding window + stitching)
# =====================================================================
def make_features(df, lags_dict, target=TARGET):
    core = list(lags_dict.keys())
    out = pd.DataFrame(index=df.index)
    out['Target'] = df[target]
    for var, lags in lags_dict.items():
        for lag in lags:
            out[f"{var}_lag{lag}"] = df[var].shift(lag)
    out = out.dropna()
    return out.drop(columns=['Target']), out['Target']

def make_test_features(df_train, df_test, lags_dict, target=TARGET):
    """Stitching: ghép max_lag dòng cuối train vào đầu test trước khi shift."""
    max_lag = max(max(l) for l in lags_dict.values())
    df_stitch = pd.concat([df_train.iloc[-max_lag:], df_test])
    return make_features(df_stitch, lags_dict, target)

# =====================================================================
# METRICS + DIEBOLD-MARIANO (HLN)
# =====================================================================
def theil_u2(y_true, y_pred, y_naive):
    """U2 = RMSE(model)/RMSE(naive). <1 = thắng naive."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2)) / np.sqrt(np.mean((y_true - y_naive) ** 2))

def metrics(y_true, y_pred, y_naive):
    e = y_true - y_pred
    return dict(
        MAE=np.mean(np.abs(e)),
        RMSE=np.sqrt(np.mean(e ** 2)),
        MAPE=np.mean(np.abs(e / y_true)) * 100,
        TheilU2=theil_u2(y_true, y_pred, y_naive),
    )

def dm_test_hln(e1, e2, h=1, loss='squared'):
    """
    Diebold-Mariano (1995) với hiệu chỉnh small-sample Harvey-Leybourne-Newbold (1997).
    e1, e2: sai số dự báo của model 1 và 2. H0: cùng độ chính xác.
    Trả về (DM_stat_HLN, p_value theo t(n-1)).
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = (e1 ** 2 - e2 ** 2) if loss == 'squared' else (np.abs(e1) - np.abs(e2))
    n = len(d)
    dbar = d.mean()
    # phương sai dài hạn với cửa sổ h-1 (h=1 -> chỉ gamma0)
    gamma0 = np.mean((d - dbar) ** 2)
    lrv = gamma0
    for k in range(1, h):
        gk = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        lrv += 2 * gk
    if lrv <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(lrv / n)
    # HLN correction
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(np.abs(hln), df=n - 1))
    return hln, p

# =====================================================================
# A9: KIỂM TRA SỐ HỌC — Synchronizer bảo toàn cross-correlation
# =====================================================================
def cross_corr_preservation(df_orig, df_aug, max_lag=12):
    """
    So sánh ma trận cross-correlation (mọi cặp biến, lag -max..max)
    giữa dữ liệu gốc và augmented. Trả về sai lệch tuyệt đối lớn nhất.
    """
    cols = list(df_orig.columns)
    diffs = []
    for i, a in enumerate(cols):
        for b in cols[i:]:
            xa_o = (df_orig[a] - df_orig[a].mean()) / df_orig[a].std(ddof=0)
            xb_o = (df_orig[b] - df_orig[b].mean()) / df_orig[b].std(ddof=0)
            xa_g = (df_aug[a] - df_aug[a].mean()) / df_aug[a].std(ddof=0)
            xb_g = (df_aug[b] - df_aug[b].mean()) / df_aug[b].std(ddof=0)
            n = len(xa_o)
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    co = np.mean(xa_o.values[lag:] * xb_o.values[:n - lag])
                    cg = np.mean(xa_g.values[lag:] * xb_g.values[:n - lag])
                else:
                    co = np.mean(xa_o.values[:n + lag] * xb_o.values[-lag:])
                    cg = np.mean(xa_g.values[:n + lag] * xb_g.values[-lag:])
                diffs.append(abs(co - cg))
    return float(np.max(diffs)), float(np.mean(diffs))

# =====================================================================
# HAMILTON FILTER REAL-TIME (refit hệ số tại mỗi origin — không leakage)
# =====================================================================
def hamilton_realtime(y_log, h=H_HAMILTON, p=P_HAMILTON):
    """
    Hamilton (2018) regression filter fit CHỈ trên dữ liệu y_log (1D array) hiện có.
    Trả về (cycle_series, beta, trend_next):
      - cycle_series: residual y_t - trend_t cho t = h+p-1 .. T-1
      - trend_next: trend dự tính cho quan sát KẾ TIẾP (t = T) — chỉ dùng
        y[T-h], ..., y[T-h-p+1] (đều đã quan sát được vì h >= 1).
    """
    y = np.asarray(y_log, float)
    T = len(y)
    t_idx = np.arange(h + p - 1, T)
    X = np.column_stack([np.ones(len(t_idx))] + [y[t_idx - h - i] for i in range(p)])
    beta, *_ = np.linalg.lstsq(X, y[t_idx], rcond=None)
    trend = X @ beta
    cycle = y[t_idx] - trend
    x_next = np.concatenate([[1.0], [y[T - h - i] for i in range(p)]])
    trend_next = float(x_next @ beta)
    return cycle, beta, trend_next

def realtime_stationary_panel(df_log_hist, cols):
    """Cycle real-time cho các cột chỉ định, trên lịch sử df_log_hist (đến t-1)."""
    out = {}
    trend_next = {}
    for c in cols:
        cyc, _, tn = hamilton_realtime(df_log_hist[c].values)
        out[c] = cyc
        trend_next[c] = tn
    return pd.DataFrame(out), trend_next

# =====================================================================
# PHASE B: AUGMENT MỞ RỘNG (mechanism arms + matched-variance chaos)
# =====================================================================
def augment_flex(df_train_core, scenario, intensity='mild', rng=None,
                 noise_shuffle=True, chaos_phase_max=None, chaos_amp_halfwidth=None):
    """
    Mở rộng augment(): scenario thêm 'noiseonly' (BC giữ nguyên, chỉ shuffle noise),
    'chaos_matched' (per-bin random với biên độ pha/amp tùy chỉnh — để variance-matching),
    và cờ noise_shuffle=False (sync_nonoise arm).
    """
    if rng is None:
        rng = np.random.default_rng(MASTER_SEED)
    P = INTENSITY[intensity]
    cols = list(df_train_core.columns)
    mu, sd = df_train_core.mean(), df_train_core.std(ddof=0)
    Z = (df_train_core - mu) / sd
    N = len(Z)
    bc_pos, noise_pos = _band_indices(N)
    F_dict = {c: fft(Z[c].values) for c in cols}

    if scenario == 'sync':
        alpha = rng.uniform(P['amp_lo'], P['amp_hi'])
        dtheta = rng.normal(0, P['phase_sd'])
        for c in cols:
            F = F_dict[c]
            F[bc_pos] = np.abs(F[bc_pos]) * alpha * np.exp(1j * (np.angle(F[bc_pos]) + dtheta))
            _hermitian(F, bc_pos, N)
    elif scenario == 'chaos':
        for c in cols:
            F = F_dict[c]
            alpha_k = rng.uniform(P['amp_lo'], P['amp_hi'], size=len(bc_pos))
            dtheta_k = rng.uniform(-P['chaos_phase'], P['chaos_phase'], size=len(bc_pos))
            F[bc_pos] = np.abs(F[bc_pos]) * alpha_k * np.exp(1j * (np.angle(F[bc_pos]) + dtheta_k))
            _hermitian(F, bc_pos, N)
    elif scenario == 'chaos_matched':
        pm = chaos_phase_max if chaos_phase_max is not None else P['chaos_phase']
        ah = chaos_amp_halfwidth if chaos_amp_halfwidth is not None else 0.2
        for c in cols:
            F = F_dict[c]
            alpha_k = rng.uniform(1 - ah, 1 + ah, size=len(bc_pos))
            dtheta_k = rng.uniform(-pm, pm, size=len(bc_pos))
            F[bc_pos] = np.abs(F[bc_pos]) * alpha_k * np.exp(1j * (np.angle(F[bc_pos]) + dtheta_k))
            _hermitian(F, bc_pos, N)
    elif scenario == 'warper':
        beta = rng.uniform(P['warp_lo'], P['warp_hi'])
        alpha = rng.uniform(P['amp_lo'], P['amp_hi'])
        for c in cols:
            F = F_dict[c]
            mag = np.abs(F[bc_pos])
            ph = np.unwrap(np.angle(F[bc_pos]))
            cs_mag = CubicSpline(bc_pos.astype(float), mag, extrapolate=True)
            cs_ph = CubicSpline(bc_pos.astype(float), ph, extrapolate=True)
            src = np.clip(bc_pos / beta, bc_pos[0], bc_pos[-1])
            F[bc_pos] = cs_mag(src) * alpha * np.exp(1j * cs_ph(src))
            _hermitian(F, bc_pos, N)
    elif scenario == 'noiseonly':
        pass  # BC band giu nguyen
    else:
        raise ValueError(scenario)

    if noise_shuffle:
        _noise_shuffle(F_dict, noise_pos, rng, N)

    out = {c: np.real(ifft(F_dict[c])) for c in cols}
    return pd.DataFrame(out, index=df_train_core.index) * sd + mu

# =====================================================================
# PHASE B: EXTERNAL AUGMENTATION BASELINES
# =====================================================================
def aug_mbb(df, rng, block_len=12):
    """Moving block bootstrap (Künsch 1989): resample khối HÀNG (joint mọi cột)."""
    N = len(df)
    idx = []
    while len(idx) < N:
        s = rng.integers(0, N - block_len + 1)
        idx.extend(range(s, s + block_len))
    return df.iloc[idx[:N]].reset_index(drop=True)

def aug_jitter(df, rng, scale=0.1):
    """Gaussian jitter: noise ~ N(0, (scale*std_col)^2)."""
    out = df.copy().reset_index(drop=True)
    for c in out.columns:
        out[c] = out[c] + rng.normal(0, scale * out[c].std(ddof=0), size=len(out))
    return out

def aug_freqmask(df, rng, mask_frac=0.1):
    """FrAug-style FreqMask: zero ngẫu nhiên mask_frac bin tần số dương, per-variable."""
    out = {}
    N = len(df)
    mu, sd = df.mean(), df.std(ddof=0)
    Z = (df - mu) / sd
    npos = N // 2
    for c in df.columns:
        F = fft(Z[c].values)
        k = rng.choice(np.arange(1, npos + 1), size=max(1, int(mask_frac * npos)), replace=False)
        F[k] = 0
        for i in k:
            if N - i < N:
                F[N - i] = 0
        out[c] = np.real(ifft(F))
    return pd.DataFrame(out, index=df.index) * sd + mu

def aug_freqmix(df, rng, mix_frac=0.2, block_len=12):
    """FrAug-style FreqMix: hoán đổi mix_frac bin tần số với phổ của một MBB surrogate."""
    donor = aug_mbb(df, rng, block_len)
    out = {}
    N = len(df)
    mu, sd = df.mean(), df.std(ddof=0)
    Z = (df - mu) / sd
    Zd = (donor - donor.mean()) / donor.std(ddof=0)
    npos = N // 2
    for c in df.columns:
        F = fft(Z[c].values)
        Fd = fft(Zd[c].values)
        k = rng.choice(np.arange(1, npos + 1), size=max(1, int(mix_frac * npos)), replace=False)
        F[k] = Fd[k]
        for i in k:
            F[N - i] = np.conjugate(F[i])
        out[c] = np.real(ifft(F))
    return pd.DataFrame(out, index=df.index) * sd + mu

# =====================================================================
# PHASE B: CLARK-WEST (nested forecast comparison)
# =====================================================================
def clark_west(e_base, e_aug, f_base, f_aug):
    """Clark & West (2007) adjusted statistic. CW>0: augmented tốt hơn (nested null)."""
    e_base, e_aug = np.asarray(e_base, float), np.asarray(e_aug, float)
    adj = (np.asarray(f_base) - np.asarray(f_aug)) ** 2
    d = e_base ** 2 - (e_aug ** 2 - adj)
    n = len(d)
    dbar = d.mean()
    se = np.sqrt(np.mean((d - dbar) ** 2) / n)
    if se == 0:
        return np.nan, np.nan
    cw = dbar / se
    p = 1 - stats.t.cdf(cw, df=n - 1)   # one-sided (improvement)
    return cw, p
