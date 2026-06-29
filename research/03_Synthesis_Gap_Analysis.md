# Stage 1 — Synthesis & Gap Analysis
*deep-research Phase 3 | 2026-06-06 | Nguồn: 02_Annotated_Bibliography.md (số # tham chiếu theo file đó)*

## Theme 1 — Augmentation là CÓ ĐIỀU KIỆN, không phải universal good

Hội tụ chứng cứ từ 4 nguồn độc lập:
- **Dominant Shuffle (#6, arXiv preprint — bị reject ICLR 2025)**: perturbation toàn phổ tạo domain gap quá lớn → HẠI; chỉ perturbation giới hạn (dominant frequencies) mới giúp.
- **Semenoglou et al. (#9)**: lợi ích augmentation co lại khi train set lớn.
- **Bandara et al. (#8)**: giúp nhiều nhất ở data-scarce regimes.
- **Iwana & Uchida (#2)**: hiệu quả phụ thuộc method × dataset; có thể âm.

**Hệ quả cho bài báo:** Nghịch lý "Baseline thắng" trong kết quả hiện tại KHÔNG phải bug — nó **tái xác nhận dự đoán của literature** (Chaos = full-band per-frequency perturbation → domain gap). Đây là xương sống cho framing "khi nào giúp/hại". Literature tiên đoán thứ tự: Chaos hại nhất < Synchronizer/Time-Warper (band-limited, structure-preserving) có cơ hội giúp — kiểm chứng được bằng thực nghiệm Phase A.

## Theme 2 — Lineage lý thuyết của 3 kịch bản (bảng định vị cho Related Work)

| Kịch bản | Tổ tiên thống kê | Tổ tiên ML |
|---|---|---|
| Chaos (per-k random amp+phase) | Theiler 1992 phase randomization (#10) | RobustTAD (#4), Schwabedal (#12) |
| Time-Warper (frequency scaling) | — (mới nhất) | STAug spectral reweighting (#5), FrAug (#3) |
| Synchronizer (scalar amp+phase) | IAAFT (#11) — structure-preserving surrogates | RobustTAD (#4) |
| Noise-band synchronized shuffle | Theiler surrogates đa biến | — |

**Citation phương pháp then chốt: TFT-bootstrap (Kirch & Politis 2011, #51)** — resample phase/magnitude của Fourier coefficients rồi IFFT, có functional limit theorem. Đây là scaffolding lý thuyết chính danh cho toàn bộ augmentation operator; nâng bài báo từ "heuristic ML trick" lên "có nền tảng thống kê".

## Theme 3 — Hamilton filter: defensible nhưng phải trình bày cân bằng

- Ủng hộ: Hamilton 2018 (#14 — HP gây spurious cycles); Phillips & Jin 2021 (#19 — HP không loại stochastic trend); Quast & Wolters 2022 (#16 — one-sided phù hợp real-time, no look-ahead bias).
- Phản biện PHẢI đưa vào: Schüler 2018 (#15 — gain distortion, khuếch đại nhiễu cao tần); Hodrick 2020 (#17 — HP/BK tốt hơn ở DGP phức tạp).
- **Twist biện minh riêng của ta:** phê phán của Schüler (Hamilton filter để lọt nhiễu cao tần) lại chính là lý do ta xử lý riêng dải Noise (<18 tháng) bằng synchronized phase shuffle — biến điểm yếu thành thiết kế.

## Theme 4 — Trục modeling-space được literature chống lưng đầy đủ

- Januschowski et al. 2022 (#44): trees không ngoại suy → bắt buộc detrend/difference trước khi dùng XGBoost/RF cho chuỗi có trend. → biện minh kịch bản (a) log-level là diagnostic benchmark.
- Medeiros 2021 (#29) + Goulet Coulombe 2022 (#31): RF/nonlinearity thắng trên FRED-MD → tabular ML là lựa chọn hợp lệ, không cần deep learning.
- Naghi 2024 (#30): RF thất bại trong 2020–22 high-inflation → cửa sổ test 2025–26 phải được phân tích cẩn trọng; rolling-origin càng cần thiết.
- Benchmark floor: Atkeson-Ohanian (#34), UC-SV (#36), ARIMA — thiếu chúng là desk-reject risk ở journal kinh tế lượng.

## Theme 5 — Đánh giá với 12 quan sát: làm đúng chuẩn

- DM test thuần sẽ over-reject với n=12 → **bắt buộc HLN correction (#38)** + đọc Diebold 2015 (#39) để tránh "use/abuse" (DM so sánh forecasts, không model-select nested).
- Rolling-origin (Tashman #40, Bergmeir & Benítez #41, FPP3 #43) là giải pháp chính cho small-window: nhiều origins × 12 tháng thay vì 1 lát cắt.

## Mâu thuẫn trong literature & cách xử lý

| Mâu thuẫn | Hai phía | Resolution trong bài |
|---|---|---|
| Hamilton vs HP | #14/#19 vs #15/#17 | Trình bày cả hai; chọn Hamilton vì one-sided/forecasting; limitation: không tối ưu mọi DGP |
| Augmentation giúp vs hại | #3/#8 vs #6/#9 | Chính là RQ của ta — điều kiện hóa theo intensity × band × data regime |
| ML thắng vs thua trong macro | #29/#31 vs #30/#33 | Regime-dependent; thiết kế rolling-origin bắt được cả hai regime |

## Gap Analysis (sau adversarial verification)

**Đã bị chiếm:** (i) FFT augmentation cho forecasting — FrAug; (ii) dichotomy causality-preserving/-disturbing — CAROTS (ICML 2025, anomaly detection, causal-graph based); (iii) surrogate-as-augmentation — Schwabedal; (iv) augmentation cho inflation forecasting — JRFM 2025 (MBB time-domain).

**Còn trống (đóng góp của ta):**
1. Band-selective Fourier augmentation nhắm vào business-cycle band (18–96 tháng) định nghĩa theo Baxter-King — chưa ai làm cho augmentation.
2. Controlled ablation causality-preserving vs -breaking TRONG miền Fourier cho forecasting.
3. Trên FRED-MD / dữ liệu vĩ mô với tabular ML (XGBoost/RF/Linear) — mọi paper đe dọa đều dùng DL.
4. Kết nối augmentation với nền tảng kinh tế lượng (TFT-bootstrap, surrogate data, spectral shape của Granger).

**5 papers BẮT BUỘC cite để định vị trung thực:** CAROTS (#54), FrAug (#3), Schwabedal (#12), JRFM-MBB (#55), Wave-Mask/Mix (#7).

## Devil's Advocate — CHECKPOINT 2

1. **Cherry-picking check: PASS** — corpus chứa cả negative results (#2, #6, #9) và critiques của phương pháp ta chọn (#15, #17).
2. **Confirmation bias: PASS có điều kiện** — framing trung lập đã khóa; Phase A không được tune augmentation cho đến khi "thắng" rồi mới báo cáo (pre-specify grid sensitivity analysis).
3. **🔴 Confound mới phát hiện:** Chaos vs Synchronizer hiện khác nhau ở **HAI thứ cùng lúc**: (per-frequency vs scalar randomness) VÀ (mức độ phá vỡ waveform). Nếu Chaos thua, không tách được nguyên nhân. Đề xuất Phase A: thêm biến thể trung gian hoặc grid cường độ để tách confound (ví dụ Chaos với Δθ_k ∼ N(0, 0.5) nhỏ thay vì U(-π,π)).
4. **Alternative explanation phải kiểm tra:** augmentation thất bại có thể do **volume** (1x copy) chứ không phải **type** — Phase A bắt buộc thử 1x/3x/5x copies.
5. **Verdict: PASS** — sang Phase A/Stage 2 với 2 yêu cầu thiết kế bổ sung (mục 3, 4).

## Yêu cầu chuyển giao cho Phase A (experiment fixes) — tổng hợp cuối

| # | Yêu cầu | Nguồn gốc |
|---|---|---|
| A1 | Implement Time-Warper (kịch bản thiếu) | Spec gốc |
| A2 | True one-step-ahead loop thay batch predict | Spec gốc + notebook audit |
| A3 | Rolling-origin evaluation (nhiều origins) | DA-1 #1, Tashman #40 |
| A4 | DM test + HLN correction | #37, #38 |
| A5 | Benchmarks: AO random-walk, ARIMA, UC-SV (tối thiểu AO+ARIMA) | #34, #36 |
| A6 | Modeling-space ablation: log-level / Δlog / Hamilton cycle | #44, user request |
| A7 | Sensitivity: cường độ augment (α, Δθ grid) + volume (1x/3x/5x) | DA-2 #3, #4 |
| A8 | Giảm cường độ thử nghiệm: α∼U(0.8,1.2) variant | #6 Dominant Shuffle |
| A9 | Chứng minh phụ lục: scalar phase shift bảo toàn cross-spectrum | DA-1 #5 |
