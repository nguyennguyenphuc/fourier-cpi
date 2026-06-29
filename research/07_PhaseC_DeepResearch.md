# Phase C — Deep Research Findings (5 nhánh, 06/06/2026)
*Mọi nguồn đã verify (DOI/URL trong báo cáo gốc của từng agent). Tóm tắt quyết định.*

## DR1 — Cơ chế Medeiros et al. (2021) [đọc tận bảng số gốc + replication]

- Target: **monthly inflation rate** (Δlog CPI, log-difference 1 lần); direct multi-horizon h=1..12 + accumulated 3/6/12.
- Features: **122 FRED-MD series + 4 PCA factors + 4 lags toàn bộ + 4 AR terms = 508 predictors**.
- RMSE ratio RF/RW (Table 5a, OOS 1990–2015): **h=1: 0.844** (gain nhỏ nhất) vs h=2–12: 0.685–0.738. So với AR ở h=1 chỉ còn ~6% gain. Naghi 2024 replication xác nhận độc lập (h=1: 0.85 vs h≥2: 0.72–0.78) + RF **thua RW trong 2020–22**.
- Replication phải sửa **2 look-ahead bugs trong code gốc** (PCA dùng data đến t+h−1!) — cảnh báo trực tiếp cho C3 của ta.
- **Hệ quả C3**: mở rộng biến chỉ đáng kỳ vọng ở h≥2; benchmark phải là AR/ARIMA chứ không phải RW; quantile variants (QRF) đáng thử.

## DR2 — Forecast combination puzzle

- Canonical: Stock-Watson 2004 (DOI 10.1002/for.928); Smith-Wallis 2009 (10.1111/j.1468-0084.2008.00541.x); Claeskens et al. 2016 (10.1016/j.ijforecast.2015.12.005). Giải thích = estimation error của weights.
- Với **60 origins, 2–4 components: simple mean là tối ưu thực hành**; full Granger-Ramanathan sẽ thua (đúng như C1 quan sát: GR pools tệ nhất). Nâng cấp hợp lệ duy nhất: inverse-MSE diagonal shrunk về equal, hoặc Diebold-Shin trimming (10.1016/j.ijforecast.2018.09.006).
- Inflation là biến duy nhất có bằng chứng combination-beyond-mean (Genre et al. 2013, 10.1016/j.ijforecast.2012.06.004) nhưng không sống sót reality-check.

## DR3 — Trần khả-dự-báo h=1 (QUYẾT ĐỊNH FRAMING)

- Đồng thuận văn liệu: **ở h=1 monthly US CPI, ngang benchmark là best-case thực tế**. Stock-Watson 2007: khó cải thiện univariate benchmarks; Faust-Wright 2013: edge ngắn hạn đến từ **nowcast** (survey, dữ liệu component real-time như giá xăng) chứ không phải model class.
- ML h=1 wins: nhỏ, regime-dependent, **sụp đổ 2020–22**; UCSV là model duy nhất bám turning points.
- Disaggregation (dự báo components rồi cộng): thắng chủ yếu ở 1–2 năm; h=1 wins tồn tại nhưng specification-dependent.
- **Hệ quả cho paper**: kết quả "120 tháng + augmentation = ngang ARIMA full-history" ở h=1 nên được đóng khung là **đạt trần đã được văn liệu chứng minh** — không phải thất bại. Benchmark đầy đủ nên thêm UCSV.

## DR4 — Hybrid Zhang (ML trên residual ARIMA)

- Zhang 2003 (Neurocomputing 50:159–175, DOI 10.1016/S0925-2312(01)00702-0); phê phán Khashei-Bijari 2011 (10.1016/j.asoc.2010.10.015): nếu residual ARIMA ≈ white noise → ML chỉ thêm variance.
- Prior cho h=1 US CPI: **0.25–0.35**. Gate: Ljung-Box whiteness. Thiết kế C2 của ta đã ở dạng KB (ML thấy panel gốc + residual lags), tốt hơn additive thuần.

## DR5 — Lý thuyết noise augmentation (QUÀ CHO PAPER)

- **Tổ tiên chính danh của noise-band shuffle: TFT surrogates** — Nakamura, Small & Hirata (2006), *Phys. Rev. E* 74, 026205: giữ pha low-frequency (trend), random hóa pha high-frequency — đúng cấu trúc phương pháp của ta. + BPR surrogates (Guarin et al. 2011, arXiv:1101.6063) cho partial shuffle.
- Lý thuyết: Bishop 1995 (noise = Tikhonov, 10.1162/neco.1995.7.1.108) + Dhifallah-Lu 2021 (ICML, arXiv:2102.07379 — số copies = cường độ ridge penalty) — NHƯNG không transfer sang trees; với GBM phải frame là **"on-manifold distribution enrichment"** (giải thích đúng vì sao Gaussian jitter off-manifold thất bại).
- **Khoảng trống văn liệu: chưa có A/B IAAFT vs naive phase randomization như augmentation** → C4 arm IAAFT (multivariate/synchronized — novel) là kết quả publishable bất kể chiều nào.
- Dose theory: inverted-U (arXiv:2510.08095); synthetic:real ~0.2–0.5 thường tối ưu → grid copies của ta (1/5/10/20 ≈ ratio 1–20) nên chú ý vùng thấp.
- Cảnh báo: augmentation làm đổi feature importance của XGBoost (Sci Rep 2025) — nên report importance shift.

## Điều chỉnh chương trình sau DR + C1

| Thay đổi | Lý do |
|---|---|
| C1: dừng ở kết quả hiện tại (pool 0.7653, p=.37) — báo cáo là "direction right, n=60 underpowered"; giữ EW 3-leg làm production recommendation | DR2: không có scheme nào tốt hơn ở n=60 |
| C2: chạy với gate Ljung-Box, kỳ vọng null có kiểm soát | DR4 prior 0.25–0.35 |
| **Mặt trận chính: C3×C5 gộp** — FRED-MD đầy đủ (122 vars + factors, guard PCA leakage), direct h∈{3,6,12}, Δlog space, có/không augmentation, benchmarks AR/ARIMA/UCSV/AO-h | DR1+DR3: nơi duy nhất văn liệu chứng minh có thể THẮNG |
| C4: thêm arm IAAFT-synchronized + cutoff/fraction sweep theo TFT/BPR framing | DR5: novel + publishable |
| Paper framing h=1: "đạt trần văn liệu" + cite Faust-Wright, TFT surrogates, Bishop/Dhifallah-Lu | DR3+DR5 |
