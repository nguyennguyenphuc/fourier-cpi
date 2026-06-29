"""
extract_paper_numbers.py
After E5, E6, E7, E8a CSVs are complete, run this to get ready-to-paste numbers
for §5.9 and §5.10 of draft_v2.md.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

R = os.path.join(os.path.dirname(__file__), 'results')

def sep(title): print(f"\n{'='*60}\n{title}\n{'='*60}")

# ── E5: FrAug Parameter Sweep ─────────────────────────────────
e5_path = f"{R}/E5_fraug_sweep.csv"
if os.path.exists(e5_path):
    sep("E5: FrAug Parameter Sweep")
    e5 = pd.read_csv(e5_path)
    agg = e5.groupby(['AugType','Param','Model'])['RMSE'].mean()

    for aug_type in ['FreqMask','FreqMix']:
        sub = e5[e5.AugType == aug_type]
        # RMSE range per model, across all params
        for m in ['LR','RF','XGB']:
            vals = agg[aug_type].xs(m, level='Model') if aug_type in agg.index else \
                   sub[sub.Model==m].groupby('Param')['RMSE'].mean()
            print(f"  {aug_type} | {m}: RMSE min={vals.min():.4f} max={vals.max():.4f} "
                  f"range={vals.max()-vals.min():.4f}")

    # Overall RMSE range across all aug types/params/models
    all_rmse = e5.groupby(['AugType','Param','Model'])['RMSE'].mean()
    print(f"\n  Overall RMSE range (all params, all models): "
          f"{all_rmse.min():.4f} – {all_rmse.max():.4f}")
    print(f"  Max within-method spread: {all_rmse.groupby(level=['AugType','Model']).apply(lambda x: x.max()-x.min()).max():.4f}")
else:
    print("E5 CSV not yet available.")

# ── E6: Band-Selective Ablation ───────────────────────────────
e6_path = f"{R}/E6_band_selective.csv"
if os.path.exists(e6_path):
    sep("E6: Band-Selective Ablation")
    e6 = pd.read_csv(e6_path)
    arms = ['noaug','freqmask_bc','freqmask_wideband','freqmix_bc','freqmix_wideband','sync_mild']

    for m in ['LR','RF','XGB']:
        sub_m = e6[e6.Model == m]
        noaug_s = sub_m[sub_m.Arm=='noaug'].set_index('Stream')['RMSE']
        print(f"\n  Model: {m}  (noaug mean RMSE = {noaug_s.mean():.4f})")
        for arm in arms:
            if arm == 'noaug': continue
            arm_s = sub_m[sub_m.Arm==arm].set_index('Stream')['RMSE']
            # Paired t-test across streams
            common = noaug_s.index.intersection(arm_s.index)
            diff = noaug_s[common] - arm_s[common]  # positive = arm is better
            t, p = stats.ttest_1samp(diff, 0)
            direction = "better" if diff.mean() > 0 else "worse"
            print(f"    {arm:25s}: mean ΔRMSE={diff.mean():+.4f} {direction}, "
                  f"t({len(diff)-1})={t:.2f}, p={p:.3f}  (stream t-test, n={len(diff)})")
else:
    print("E6 CSV not yet available.")

# ── E7: Hamilton h×p Sensitivity ─────────────────────────────
e7_path = f"{R}/E7_hamilton_sensitivity.csv"
if os.path.exists(e7_path):
    sep("E7: Hamilton h×p Sensitivity")
    e7 = pd.read_csv(e7_path)
    # For each model, condition: which (h,p) cell gives min RMSE?
    for kind in ['noaug','sync_mild']:
        sub_k = e7[e7.Kind == kind]
        agg7 = sub_k.groupby(['h','p','Model'])['RMSE'].mean().reset_index()
        print(f"\n  Condition: {kind}")
        for m in ['LR','RF','XGB']:
            sub_m = agg7[agg7.Model == m]
            best_idx = sub_m['RMSE'].idxmin()
            best = sub_m.loc[best_idx]
            worst = sub_m.loc[sub_m['RMSE'].idxmax()]
            h6p4_rmse = sub_m[(sub_m.h==6) & (sub_m.p==4)]['RMSE'].values
            h24_rmse = sub_m[sub_m.h==24]['RMSE'].values
            delta = h6p4_rmse[0] - h24_rmse.mean() if len(h6p4_rmse) else float('nan')
            print(f"    {m}: best={best.h:.0f},{best.p:.0f} RMSE={best.RMSE:.4f}; "
                  f"worst={worst.h:.0f},{worst.p:.0f} RMSE={worst.RMSE:.4f}; "
                  f"h6p4 vs h24_avg: {delta:+.4f}")

    # NOTE: noaug RMSE is constant across all (h,p) cells because LAGS_BASE is fixed
    # and raw_t = (total - N_OOS) + i is invariant to h/p. So only sync_mild varies.
    sub_sync = e7[e7.Kind == 'sync_mild']
    agg7_sync = sub_sync.groupby(['h','p','Model'])['RMSE'].mean().reset_index()

    n_wins = 0
    for m in ['LR','RF','XGB']:
        sub_m = agg7_sync[agg7_sync.Model == m]
        best_cell = sub_m.loc[sub_m['RMSE'].idxmin(), ['h','p']]
        if best_cell['h'] == 6 and best_cell['p'] == 4:
            n_wins += 1
    print(f"\n  sync_mild: h=6,p=4 is best in {n_wins}/3 models  [=> E7_SYNC_WINS = {n_wins} of 9 cells]")

    # RMSE delta: h=24 minus h=6,p=4 under sync_mild (positive = h6p4 wins)
    deltas = []
    for m in ['LR','RF','XGB']:
        sub_m = agg7_sync[agg7_sync.Model == m]
        h6p4 = sub_m[(sub_m.h==6)&(sub_m.p==4)]['RMSE'].values
        h24_cells = sub_m[sub_m.h==24]['RMSE'].values
        if len(h6p4) and len(h24_cells):
            deltas.extend(h24_cells - h6p4[0])
    if deltas:
        dmin, dmax = min(deltas), max(deltas)
        print(f"\n  RMSE delta (h24 minus h6p4, sync_mild): min={dmin:.4f} max={dmax:.4f}")
        print(f"  => §5.10 placeholder: [E7_H24_DELTA_RANGE] = {dmin:.3f}–{dmax:.3f}")

    print("\n  noaug: RMSE is constant across all cells (by construction — see §5.10 explanation)")
else:
    print("E7 CSV not yet available.")

# ── E8a: Permutation Test ─────────────────────────────────────
e8a_path = f"{R}/E8a_permutation_test.csv"
if os.path.exists(e8a_path):
    sep("E8a: Permutation Test (XGBoost only)")
    e8a = pd.read_csv(e8a_path)
    print(e8a.to_string(index=False))
    # p-value = fraction of null RMSE <= observed aug RMSE
    for _, row in e8a.iterrows():
        n_below = int(round(row.p_permutation * row.N_perm))
        print(f"\n  Scenario={row.Scenario}: RMSE_actual={row.RMSE_actual:.4f}, "
              f"null_mean={row.RMSE_null_mean:.4f} ± {row.RMSE_null_sd:.4f}, "
              f"p={row.p_permutation:.3f} ({n_below} of {int(row.N_perm)} permutations)")
else:
    print("E8a CSV not yet available.")

# ── E8b: Bootstrap CI ─────────────────────────────────────────
e8b_path = f"{R}/E8b_bootstrap_ci.csv"
if os.path.exists(e8b_path):
    sep("E8b: Bootstrap CI (already in paper)")
    e8b = pd.read_csv(e8b_path)
    print(e8b.to_string(index=False))
else:
    print("E8b CSV not yet available.")

# ── E8c: Stream Convergence ───────────────────────────────────
e8c_path = f"{R}/E8c_stream_convergence.csv"
if os.path.exists(e8c_path):
    sep("E8c: Stream Convergence")
    e8c = pd.read_csv(e8c_path)
    print(e8c.groupby(['n_streams','Model','Scenario'])['RMSE'].mean().round(4).to_string())
else:
    print("E8c CSV not yet available.")

print("\n" + "="*60)
print("DONE — copy above numbers into §5.9 and §5.10")
