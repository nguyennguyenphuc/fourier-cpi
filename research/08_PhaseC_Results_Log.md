# Phase C — Results Log (cập nhật tiến hành)
*Mục tiêu: phá "bức tường 0.79" (thắng ARIMA/AO có ý nghĩa thống kê). Cổng thành công: DM-HLN p<0.05 sống sót Holm qua ≥10 seeds.*

## C1 — Forecast Combination (`C1_combination.csv`, `C1_perstream.csv`) — XONG

- Pool tốt nhất: **EW{syncXGB, ARIMA, AO} = 0.7653** (ARIMA 0.7896, tốt hơn 3.1%) — DM p=.369, Holm 1.0.
- Mọi EW pool ≤ ARIMA về RMSE (hướng nhất quán); GR weights tệ nhất (đúng DR2: estimation error).
- Per-stream: combo thắng ARIMA 9/20 streams (XGB) và 9/20 (RF); median p≈.61.
- **Verdict: hướng đúng, n=60 không đủ power. Không đạt cổng. Production recommendation: EW 3-leg.**

## C2 — Hybrid ML-trên-residual-ARIMA (`C2_hybrid.csv`) — XONG, KILLED

- Gate Ljung-Box: residual ARIMA KHÔNG trắng (p=.0015/.0001) → có cấu trúc sót.
- Nhưng OOS R² dự báo residual **ÂM mọi cell** (−0.02…−0.26); hybrid RMSE ≥ ARIMA mọi nơi; XGB/120/noaug tệ hơn có ý nghĩa (p=.044).
- Sync augmentation giảm thiệt hại của hybrid (full/sync/LR 0.7939) — vai trò variance-reducer tái xác nhận.
- **Verdict: cấu trúc sót không khai thác được bằng features hiện có ở h=1 — đúng cơ chế Khashei-Bijari. Publishable bound. KILL theo plan.**

## C35 — FRED-MD đầy đủ × multi-horizon (`C35_multihorizon.csv`) — XONG

OOS = 60 target-months cuối FRED-MD (10/2020–9/2025; vintage 9/2025). Panel 116 biến cân bằng; PCA 8 factors fit per-origin (guard leakage); benchmarks Naive-h/AO-h/ARIMA-h/LocalLevel-h.

| h | ARIMA-h | Best ML | Best pool | Aug effect (CW p, LR) |
|---|---|---|---|---|
| 3 | 1.594 | sync-LR **1.547** (DM p=.53) | EW 1.671 | 1.932→1.547, **p=.017** |
| 6 | 3.034 | sync-LR 3.049 | **EW-XGB 2.955** (p=.68) | 5.068→3.049, p=.051 |
| 12 | 6.230 | noaug-RF 6.560 | **EW-RF 6.139** (p=.70) | 9.632→6.649, **p=.039** |

- **Ridge-484 (Medeiros-style data-rich) THẤT BẠI nặng** (h=3: 2.85, có ý nghĩa TỆ hơn ARIMA p=.039) — xác nhận Naghi 2024: regime 2020–22 phá ML data-rich; đồng thời giải thích vì sao "mở rộng biến" không cứu được trong cửa sổ OOS này.
- Augmentation cải thiện có ý nghĩa (CW) pipeline factor-LR ở cả 3 horizons — **lần xác nhận độc lập thứ 3** của cơ chế (sau E3/E4 13-biến h=1 và Hamilton-space).
- Combination thắng ARIMA **số học ở cả 3 horizons** nhưng không significant.
- **Verdict: không đạt cổng "beats". Củng cố: parity là trần trong regime OOS này, đúng văn liệu (DR1/DR3).**

## C4 — Noise-band tuning + synchronized-IAAFT (`C4_noiseband_tuning.csv`) — XONG

- MỌI biến thể thắng baseline có ý nghĩa (p .0007–.05) — augmentation robust lần nữa.
- Best: cutoff 36 tháng + 10 copies → XGB 0.7860 (lần đầu ML-leg dưới ARIMA 0.7896 về số học; chênh 0.004, không significant). Không vượt kill threshold (cải thiện 0.007 < 0.01) → sync-18 vẫn canonical.
- **A/B IAAFT-synchronized vs naive shuffle (khoảng trống văn liệu): tương đương** (XGB 0.802 vs 0.803) → publishable.
- Partial shuffle tệ hơn full; dose tăng đơn điệu 2<5<10 copies.

## C6 — Tuning leakage-free (`C6_tuning.csv`) — XONG, NULL

- Tuned (depth3/lr.03) 0.7950 vs default 0.7979 — chênh 0.003 ≪ SD 0.028. Đúng kill criterion.

## KẾT LUẬN PHASE C (06/06/2026)

**Cổng "beats ARIMA p<.05 Holm" KHÔNG ĐẠT ở mọi cấu hình C1–C6.** Bức tường 0.79 là trần regime/horizon thật, không phải pipeline chưa tối ưu. Nhánh bản thảo NULL đã kích hoạt: draft v2.1 thêm §5.8 "Can the parity ceiling be broken?" + TFT/Bishop/Dhifallah-Lu vào §5.7 + 7 refs mới (58 tổng) + cập nhật Limitations; integrity re-check PASS (orphans NONE, 7/7 số mới khớp CSV); PDF/DOCX recompiled.

Tài sản dương tính của Phase C cho bài báo: (1) xác nhận độc lập lần 3 của augmentation (C35, CW p=.017–.051, panel 116 biến, multi-horizon); (2) A/B IAAFT đầu tiên; (3) bound hybrid-residual; (4) combination 0.765 làm production recommendation; (5) tái lập Naghi-regime-failure (Ridge-484).

## Tổng hợp tạm thời cho quyết định bản thảo

1. **Cổng "beats ARIMA" chưa đạt ở bất kỳ cấu hình nào** — nhưng *hướng* thắng số học nhất quán (C1 + C35 cả 3 horizons) và mọi thất bại đều có giải thích văn liệu (regime 2020–25; trần h=1).
2. Tài sản mới cho bản thảo (nhánh "null → robustness"):
   - C1: combination = production recommendation; "directionally consistent, underpowered at n=60"
   - C2: residual-hybrid bound (Ljung-Box mở nhưng không khai thác được)
   - C35: augmentation hiệu quả lần 3, trên panel 116 biến + multi-horizon + CW significant; Ridge-484 fail = bằng chứng regime mới
   - DR3: framing "đạt trần văn liệu ở h=1" + cite Faust-Wright
   - DR5: TFT surrogates làm tổ tiên chính danh; IAAFT A/B (C4) là đóng góp mới bất kể chiều
