# -*- coding: utf-8 -*-
"""Sinh figures publication-quality cho paper (PNG 300dpi, colorblind-safe Okabe-Ito)."""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_core as pc

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
FIG = os.path.join(HERE, '..', 'paper', 'figures')
os.makedirs(FIG, exist_ok=True)

# Okabe-Ito palette
C = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73',
         yellow='#F0E442', blue='#0072B2', red='#D55E00', pink='#CC79A7', gray='#888888')
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'figure.dpi': 300,
                     'axes.spines.top': False, 'axes.spines.right': False})

D = pc.load_and_decompose(os.path.join(HERE, '..', 'CPI_Features_data_Final.csv'))
df_log, dates = D['df_log'], D['dates']
N_total = len(D['df_stationary'])
RAW_OFFSET = len(df_log) - N_total

# ============ FIGURE 1: Scenario illustration + spectrum schematic ============
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
# (a) spectrum schematic
ax = axes[0]
N = 480
freqs = np.arange(1, N // 2) / N
periods = 1 / freqs
power = 1 / (freqs ** 1.2)  # Granger typical spectral shape
ax.loglog(periods, power, c=C['black'], lw=1.5)
ax.axvspan(18, 96, alpha=.18, color=C['blue'], label='Business-cycle band (18–96m):\nChaos / Time-Warper / Synchronizer')
ax.axvspan(2, 18, alpha=.15, color=C['orange'], label='Noise band (<18m):\nsynchronized phase shuffle')
ax.axvspan(96, periods.max(), alpha=.10, color=C['gray'], label='Long-run (>96m): untouched')
ax.set_xlabel('Period (months, log scale)'); ax.set_ylabel('Spectral power (log scale)')
ax.set_title('(a) Band-selective treatment of the spectrum')
ax.legend(fontsize=8, loc='lower left'); ax.invert_xaxis()
# (b) scenario illustration on CPI dlog cycle (z-scored, last 80 obs of pre-OOS)
ax = axes[1]
df_dlog = df_log.diff()
core = ['CPIAUCSL', 'OILPRICEx', 'FEDFUNDS', 'UNRATE']
panel = df_dlog.iloc[1:RAW_OFFSET + N_total - 60].reset_index(drop=True)[core]
demo = {}
for i, s in enumerate(['chaos', 'warper', 'sync']):
    demo[s] = pc.augment_flex(panel, s, intensity='mild', rng=np.random.default_rng(42 + i))
L = 80
x = np.arange(L)
ax.plot(x, panel['CPIAUCSL'].iloc[-L:].values * 100, c=C['black'], lw=2, label='Original Δlog CPI (%)')
ax.plot(x, demo['chaos']['CPIAUCSL'].iloc[-L:].values * 100, c=C['red'], ls=':', lw=1.2, label='Chaos (mild)')
ax.plot(x, demo['warper']['CPIAUCSL'].iloc[-L:].values * 100, c=C['green'], ls='--', lw=1.2, label='Time-Warper (mild)')
ax.plot(x, demo['sync']['CPIAUCSL'].iloc[-L:].values * 100, c=C['blue'], ls='-.', lw=1.4, label='Synchronizer (mild)')
ax.set_xlabel('Months (last 80 of training window)'); ax.set_ylabel('Monthly log change (%)')
ax.set_title('(b) One augmentation draw per scenario'); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG}/fig1_method.png", bbox_inches='tight'); plt.close()
print('fig1 ok')

# ============ FIGURE 2: Rolling forecasts (XGBoost, seed-averaged) ============
p = pd.read_csv(f"{R}/E4a_predictions.csv")
oos_dates = [dates.iloc[t] for t in range(N_total - 60, N_total)]
xd = [d.strftime('%Y-%m') for d in oos_dates]
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                         gridspec_kw={'height_ratios': [2.2, 1]})
ax = axes[0]
ax.plot(xd, p['y_true'], c=C['black'], lw=2.2, marker='o', ms=3, label='CPI (actual)')
ax.plot(xd, p['base|XGBoost'], c=C['gray'], ls='--', lw=1.4, label='XGBoost, no augmentation')
ax.plot(xd, p['sync|XGBoost'], c=C['blue'], ls='-', lw=1.6, label='XGBoost + Synchronizer (mild, 5 copies, seed-avg)')
ax.set_ylabel('CPIAUCSL (index level)')
ax.set_title('One-step-ahead rolling forecasts, 120-month training window (Apr 2021 – Mar 2026)')
ax.legend(fontsize=9)
ax = axes[1]
e_b = np.abs(p['y_true'] - p['base|XGBoost'])
e_s = np.abs(p['y_true'] - p['sync|XGBoost'])
ax.bar(xd, e_b - e_s, color=[C['blue'] if v > 0 else C['red'] for v in (e_b - e_s)], alpha=.8)
ax.axhline(0, c='k', lw=.8)
ax.set_ylabel('|err| gain\n(base − sync)')
ax.set_xlabel('Forecast origin')
for axx in axes:
    axx.set_xticks(xd[::6]); axx.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f"{FIG}/fig2_forecasts.png", bbox_inches='tight'); plt.close()
print('fig2 ok')

# ============ FIGURE 3: Window ladder — benefit curve ============
lad = pd.read_csv(f"{R}/E4b_window_ladder.csv")
lad['W'] = lad['Window'].replace('full', 570).astype(int)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
for m, c in [('LinearReg', C['orange']), ('RandomForest', C['green']), ('XGBoost', C['blue'])]:
    b = lad[(lad.Kind == 'baseline') & (lad.Model == m)].groupby('W').RMSE.mean()
    ax.plot(b.index, b.values, marker='o', c=c, label=f'{m} baseline')
    s = lad[(lad.Kind == 'sync') & (lad.Model == m)].groupby('W').RMSE.mean()
    ax.plot(s.index, s.values, marker='s', ls='--', c=c, alpha=.65, label=f'{m} + Sync')
ax.set_xscale('log'); ax.set_xticks([60, 90, 120, 180, 240, 570])
ax.set_xticklabels(['60', '90', '120', '180', '240', 'full'])
ax.set_xlabel('Training window (months)'); ax.set_ylabel('RMSE (CPI level)')
ax.set_title('(a) Recency effect: RMSE vs window'); ax.legend(fontsize=8)
ax = axes[1]
for m, c in [('LinearReg', C['orange']), ('RandomForest', C['green']), ('XGBoost', C['blue'])]:
    b = lad[(lad.Kind == 'baseline') & (lad.Model == m)].groupby('W').RMSE.mean()
    s = lad[(lad.Kind == 'sync') & (lad.Model == m)].groupby('W').RMSE.mean()
    gain = (b - s) / b * 100
    ax.plot(gain.index, gain.values, marker='o', c=c, label=m)
ax.axhline(0, c='k', lw=.8)
ax.set_xscale('log'); ax.set_xticks([60, 90, 120, 180, 240, 570])
ax.set_xticklabels(['60', '90', '120', '180', '240', 'full'])
ax.set_xlabel('Training window (months)'); ax.set_ylabel('RMSE gain from augmentation (%)')
ax.set_title('(b) Scarcity effect: augmentation benefit vs window'); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG}/fig3_window_ladder.png", bbox_inches='tight'); plt.close()
print('fig3 ok')

# ============ FIGURE 4: Cross-correlation preservation ============
p6c = pd.read_csv(f"{R}/P6c_crosscorr_bandfiltered.csv").set_index('Scenario')
fig, ax = plt.subplots(figsize=(7, 4))
scen = ['sync', 'warper', 'chaos']
labels = ['Synchronizer', 'Time-Warper', 'Chaos']
colors = [C['blue'], C['green'], C['red']]
x = np.arange(3)
ax.bar(x - .18, p6c.loc[scen, 'mean_abs_dev'], width=.34, color=colors, alpha=.9, label='mean |Δρ|')
ax.bar(x + .18, p6c.loc[scen, 'max_abs_dev'], width=.34, color=colors, alpha=.45, label='max |Δρ|')
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel('Cross-correlation deviation (band-filtered, lags −12…12)')
ax.set_title('Proposition 1, verified: deviation orders by causality preservation')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc='gray', alpha=.9, label='mean |Δρ|'), Patch(fc='gray', alpha=.45, label='max |Δρ|')], fontsize=9)
for i, s in enumerate(scen):
    ax.text(i - .18, p6c.loc[s, 'mean_abs_dev'] + .01, f"{p6c.loc[s,'mean_abs_dev']:.3f}", ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(f"{FIG}/fig4_crosscorr.png", bbox_inches='tight'); plt.close()
print('fig4 ok')

# ============ FIGURE 5: Seed-sweep distribution (E4a) ============
sw = pd.read_csv(f"{R}/E4a_seed_sweep.csv")
inf = pd.read_csv(f"{R}/E4a_inference.csv")
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, m in zip(axes, ['LinearReg', 'RandomForest', 'XGBoost']):
    data = [sw[(sw.Scenario == s) & (sw.Model == m)].RMSE.values for s in ['chaos', 'warper', 'sync']]
    bp = ax.boxplot(data, labels=['Chaos', 'Warper', 'Sync'], patch_artist=True, widths=.55)
    for patch, c in zip(bp['boxes'], [C['red'], C['green'], C['blue']]):
        patch.set_facecolor(c); patch.set_alpha(.55)
    base = inf[inf.Model == m].RMSE_baseline.iloc[0]
    ax.axhline(base, c=C['gray'], ls='--', lw=1.4, label='No augmentation')
    ax.set_title(m); ax.legend(fontsize=8)
axes[0].set_ylabel('RMSE across 20 augmentation seed-streams')
fig.suptitle('Data-scarce regime (120-month window, mild, 5 copies): distribution over augmentation draws', y=1.02)
plt.tight_layout()
plt.savefig(f"{FIG}/fig5_seed_sweep.png", bbox_inches='tight'); plt.close()
print('fig5 ok')

# ── Figure 6: FrAug Parameter Sweep (E5) ─────────────────────────────────────
e5_path = f"{R}/E5_fraug_sweep.csv"
if os.path.exists(e5_path):
    e5 = pd.read_csv(e5_path)
    agg5 = e5.groupby(['AugType', 'Param', 'Model'])['RMSE'].mean().reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    models_ord = [('LR', 'Linear Regression'), ('RF', 'Random Forest'), ('XGB', 'XGBoost')]
    colors_aug = {'FreqMask': C['blue'], 'FreqMix': C['orange']}

    for ax, (m, mlabel) in zip(axes, models_ord):
        sub = agg5[agg5.Model == m]
        for aug_type, grp in sub.groupby('AugType'):
            grp_s = grp.sort_values('Param')
            ax.plot(grp_s['Param'], grp_s['RMSE'],
                    marker='o', label=aug_type, color=colors_aug[aug_type], lw=1.8)
        ax.set_title(mlabel, fontsize=10)
        ax.set_xlabel('Hyper-parameter value')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('RMSE')
    fig.suptitle('E5 — FrAug Parameter Sweep (FreqMask mask_frac vs FreqMix mix_frac)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig6_fraug_sweep.png", dpi=300, bbox_inches='tight'); plt.close()
    print('fig6 ok')
else:
    print('fig6 skipped: E5_fraug_sweep.csv not found')

# ── Figure 7: Hamilton h×p Sensitivity Heatmap (E7) ─────────────────────────
e7_path = f"{R}/E7_hamilton_sensitivity.csv"
if os.path.exists(e7_path):
    e7 = pd.read_csv(e7_path)
    models_ord = [('LR', 'Linear Regression'), ('RF', 'Random Forest'), ('XGB', 'XGBoost')]

    for kind in ['noaug', 'sync_mild']:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, (m, mlabel) in zip(axes, models_ord):
            sub = e7[(e7.Kind == kind) & (e7.Model == m)]
            pivot = sub.groupby(['h', 'p'])['RMSE'].mean().unstack('p')
            im = ax.imshow(pivot.values, aspect='auto', cmap='RdYlGn_r')
            ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
            ax.set_yticks(range(len(pivot.index)));   ax.set_yticklabels(pivot.index)
            ax.set_xlabel('p'); ax.set_ylabel('h')
            ax.set_title(mlabel, fontsize=10)
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    ax.text(j, i, f"{pivot.values[i, j]:.4f}",
                            ha='center', va='center', fontsize=7)
            plt.colorbar(im, ax=ax, shrink=0.8)
        fig.suptitle(f'E7 — Hamilton h×p Sensitivity Grid ({kind})', fontsize=11)
        plt.tight_layout()
        fname = f"fig7_hamilton_heatmap_{kind}.png"
        plt.savefig(f"{FIG}/{fname}", dpi=300, bbox_inches='tight'); plt.close()
        print(f'fig7 ({kind}) ok')
else:
    print('fig7 skipped: E7_hamilton_sensitivity.csv not found')

# ── Figure 8: Stream Convergence (E8c) ────────────────────────────────────────
e8c_path = f"{R}/E8c_stream_convergence.csv"
if os.path.exists(e8c_path):
    e8c = pd.read_csv(e8c_path)
    models_ord = ['LinearReg', 'RandomForest', 'XGBoost']
    scen_colors = {'sync_mild': C['blue'], 'noaug': C['gray']}
    scen_labels = {'sync_mild': 'Sync-mild (aug)', 'noaug': 'No augmentation'}
    n_vals = sorted(e8c['n_streams'].unique())

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for ax, m in zip(axes, models_ord):
        for sc in ['sync_mild', 'noaug']:
            sub = e8c[(e8c.Model == m) & (e8c.Scenario == sc)]
            means = sub.groupby('n_streams')['RMSE'].mean()
            stds  = sub.groupby('n_streams')['RMSE'].std()
            xs = sorted(means.index)
            ys = [means[n] for n in xs]
            es = [stds[n]  for n in xs]
            ax.plot(xs, ys, marker='o', color=scen_colors[sc],
                    label=scen_labels[sc], lw=1.8)
            ax.fill_between(xs,
                            [y - e for y, e in zip(ys, es)],
                            [y + e for y, e in zip(ys, es)],
                            alpha=0.18, color=scen_colors[sc])
        ax.set_title(m, fontsize=10)
        ax.set_xlabel('Number of augmentation streams')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('RMSE')
    fig.suptitle('E8c — RMSE Convergence vs Number of Augmentation Streams', fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig8_stream_convergence.png", dpi=300, bbox_inches='tight'); plt.close()
    print('fig8 ok')
else:
    print('fig8 skipped: E8c_stream_convergence.csv not found')

print('ALL FIGURES DONE ->', FIG)
