# Stage 1 — RQ Brief & Methodology Blueprint
*Pipeline: academic-pipeline v3.11.1 | deep-research full mode | Ngày: 2026-06-06*

## Câu hỏi nghiên cứu chính (Primary RQ)

> Tăng cường dữ liệu miền tần số (Fourier-domain data augmentation) có cải thiện độ chính xác dự báo CPI của các mô hình tabular ML hay không, và mức độ bảo toàn cấu trúc nhân quả thời gian (temporal causality preservation) trong thao tác phổ quyết định hiệu quả đó như thế nào?

**Framing trung lập (theo Devil's Advocate):** "Khi nào spectral augmentation giúp/hại?" — nghịch lý baseline-thắng là đóng góp, không phải điều cần che giấu.

## Sub-questions

| # | Sub-question |
|---|---|
| SQ1 | Các phương pháp augmentation miền tần số hiện có hoạt động ra sao; khi nào augmentation giúp/hại mô hình dự báo? |
| SQ2 | Hamilton (2018) filter vs HP filter cho one-sided detrending; quy trình kiểm định tính dừng chuẩn? |
| SQ3 | Chuẩn đánh giá dự báo CPI bằng ML trên FRED-MD (metrics, DM test, cửa sổ test nhỏ)? |
| SQ4 | Gap: ablation bảo toàn vs phá vỡ nhân quả trên dải business-cycle (18–96 tháng) cho dữ liệu vĩ mô? |

**FINER: 21/25** (F4 I4 N4 E5 R4).

## Novelty claim (ĐÃ THU HẸP sau adversarial check — bắt buộc dùng wording này)

> "While Fourier-domain augmentation has been used for generic time-series forecasting (FrAug; Chen et al., 2023) and the causality-preserving-vs-disturbing augmentation dichotomy has been explored for multivariate anomaly detection (CAROTS; Kim et al., 2025), to our knowledge no prior work has combined these into a controlled ablation of causality-preserving vs causality-breaking Fourier-domain augmentation scenarios applied selectively to the business-cycle frequency band (18–96 months) of FRED-MD macroeconomic data for tabular-ML inflation forecasting."

## Scope

- **In-scope**: FRED-MD monthly (13 biến, 1978–2026); tabular ML (XGBoost, RF, Linear); Hamilton filter (h=6, p=4); 4 kịch bản phổ; đánh giá trên thang gốc CPI.
- **Out-of-scope**: LSTM/Transformer (chỉ related work); đa quốc gia; mixed-frequency nowcasting; real-time vintage (→ limitation).

## Methodology Blueprint

| Thành phần | Lựa chọn |
|---|---|
| Paradigm | Positivist — quantitative, methodological ablation study (controlled computational experiment) |
| Data | Secondary — FRED-MD (McCracken & Ng, 2016) |
| Thiết kế 2 trục ablation | **Trục 1 — Modeling space**: (a) log-level trực tiếp [diagnostic: trees không ngoại suy được] / (b) Δlog CPI [benchmark chuẩn] / (c) Hamilton trend–cycle [đề xuất] / (d) ARIMA-VAR benchmark. **Trục 2 — Augmentation**: Baseline / Chaos / Time-Warper / Synchronizer (trên trục c, optionally b) |
| Evaluation | MAE/RMSE/MAPE/Theil's U2 trên absolute level + Diebold-Mariano với hiệu chỉnh Harvey-Leybourne-Newbold (small sample) + **rolling-origin evaluation** (bắt buộc — DA Major #1) |
| Validity | Internal: no-leakage (đã audit); Construct: tách "augmentation volume" vs "type"; External: sensitivity analysis cường độ |
| Reproducibility | seed=42, quantecon 0.11.2, arch 8.0.0, data vintage ghi rõ |

## Devil's Advocate Checkpoint 1 — PASS có điều kiện

1. 🔴 Cửa sổ test 12 tháng → bắt buộc rolling-origin + HLN-corrected DM (chuyển Phase A)
2. 🔴 Framing trung lập "khi nào giúp/hại" (chuyển Stage 2)
3. 🟡 Novelty đã xác minh & thu hẹp (Phase 2 hoàn tất — xem trên)
4. 🟡 Phê phán Hamilton filter (Schüler 2018; Quast & Wolters 2022; Hodrick 2020) phải vào lit review
5. 🟡 Claim "bảo toàn 100% cross-correlation" của Synchronizer cần chứng minh phụ lục (phase shift = unitary operator trên cross-spectrum)
