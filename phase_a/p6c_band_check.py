# -*- coding: utf-8 -*-
"""P6c: kiểm tra bảo toàn cross-correlation TRÊN THÀNH PHẦN DẢI BC (band-filtered)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.fft import fft, ifft
import pipeline_core as pc

D = pc.load_and_decompose('../CPI_Features_data_Final.csv')
df = D['df_stationary']
core = ['CPIAUCSL', 'OILPRICEx', 'FEDFUNDS', 'PERMIT', 'M2SL']
df_pre = df[core].iloc[:510]

def band_filter(df_in):
    N = len(df_in)
    bc_pos, _ = pc._band_indices(N)
    out = {}
    for c in df_in.columns:
        F = fft((df_in[c] - df_in[c].mean()).values / df_in[c].std(ddof=0))
        G = np.zeros_like(F)
        G[bc_pos] = F[bc_pos]
        for i in bc_pos:
            G[N - i] = np.conjugate(F[i])
        out[c] = np.real(ifft(G))
    return pd.DataFrame(out)

rows = []
rng = np.random.default_rng(pc.MASTER_SEED)
for scen in ['sync', 'warper', 'chaos']:
    df_aug = pc.augment(df_pre, scen, intensity='strong', rng=rng)
    bf_o, bf_a = band_filter(df_pre), band_filter(df_aug)
    mx, mn = pc.cross_corr_preservation(bf_o, bf_a)
    rows.append(dict(Scenario=scen, band='BC-only', max_abs_dev=round(mx, 4), mean_abs_dev=round(mn, 4)))
out = pd.DataFrame(rows)
out.to_csv('results/P6c_crosscorr_bandfiltered.csv', index=False)
print(out.to_string(index=False))
print('\nKy vong: sync ~ 0 (bao toan chinh xac), chaos lon nhat')
