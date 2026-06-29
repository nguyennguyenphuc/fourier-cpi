# Phase A — Báo cáo Thực nghiệm Hoàn chỉnh
*2026-06-06 | Code: `phase_a/` | Kết quả: `phase_a/results/` | Notebook: `Fourier_Hamilton_v2.ipynb`*

## 1. Các lỗi của v1 đã phát hiện & sửa

| # | Lỗi v1 | Hậu quả | Sửa trong v2 |
|---|---|---|---|
| F1 | `np.random.seed(42)` bị comment-out | Kết quả không reproducible; Synchronizer dựa trên 1 draw may rủi | Mọi randomness qua `np.random.default_rng(seed)` tường minh; multi-seed (10) cho fixed-window |
| F2 | Thiếu kịch bản Time-Warper | Ablation 3/4 kịch bản | Implement bằng nội suy CubicSpline trên (magnitude, unwrapped phase) của dải BC |
| F3 | Theil U tính là U1 | Không so sánh được với naive | Đổi sang U2 = RMSE(model)/RMSE(naive) |
| F4 | `quantecon.hamilton_filter` fit hệ số trên **toàn mẫu** | Coefficient leakage — thông tin tương lai rò vào cycle/trend của quá khứ | `hamilton_realtime()`: refit OLS tại mỗi origin chỉ trên dữ liệu đã có (khớp quantecon đến 1e-10 trên cùng mẫu) |
| F5 | Trend tái tạo bằng **linear extrapolation** 30 tháng | RMSE rolling-origin nổ lên ~5.x trong giai đoạn lạm phát 2021-22 | Với h=1: trend_t = ĉ+Σb̂ᵢ·log y_{t-6-i} **tính trực tiếp từ quan sát** — không cần extrapolate |
| F6 | Đánh giá 1 cửa sổ 12 tháng cố định | Low power; giai đoạn 2025-26 "hiền" → ảo tưởng pipeline tốt | Rolling-origin 60 origins (4/2021–3/2026) + DM test với hiệu chỉnh HLN |
| F7 | XGBoost lr=0.01, n=100 | Underfit nặng | lr=0.05, n=300, depth=4, subsample 0.9 |

## 2. Thiết kế thực nghiệm cuối (đã chạy, mọi kết quả trong `phase_a/results/`)

- **P1**: Hamilton (h=6,p=4) decompose; 13/13 biến đạt consensus ≥3/4 kiểm định dừng.
- **P2** (`P2_fixed_window_agg.csv`): fixed-window 12 tháng (so sánh v1), 10 seeds.
- **P3rt** (`P3rt_rolling_origin.csv`): rolling-origin 60 origins, Hamilton real-time, h=1, 4 kịch bản × 3 models + benchmarks (NaiveRW, Atkeson-Ohanian, ARIMA-BIC).
- **P4/P4rt** (`P4_modeling_space.csv`, `P4rt_hamilton_realtime.csv`): ablation không gian mô hình hóa: log-level / Δlog / Hamilton-cycle.
- **P5rt** (`P5rt_sensitivity.csv`): grid kịch bản × cường độ (mild/strong) × volume (1/3/5), Hamilton space.
- **E1** (`E1_dlog_augmentation.csv`): augmentation trong Δlog space (full history), h=1.
- **E2** (`E2_h6_filter_matched.csv`): h=6 direct, **filter-horizon-matched** (trend_{t+6} = f(y_t..y_{t-3}) quan sát đầy đủ — không extrapolation, không leakage) + benchmarks h=6.
- **E3** (`E3_scarce_dlog.csv`): **data-scarce regime** — Δlog space, train window 120 tháng.
- **P6/P6c** (`P6c_crosscorr_bandfiltered.csv`): kiểm chứng số học bảo toàn cross-correlation (band-filtered): sync 0.014 ≪ warper 0.026 < chaos 0.206 (mean |Δρ|) — khớp chứng minh giải tích (Phụ lục A, file 04).

## 3. Kết quả chính (rolling-origin, 60 origins, thang CPI gốc)

### 3.1 h=1, full history — "không gian nào đáng sống?"

| Pipeline | RMSE tốt nhất | Theil U2 | vs Naive |
|---|---|---|---|
| Hamilton real-time + ML | 1.87 (chaos/LR) | 1.37 | THUA (p<0.07) |
| **Δlog + ML** | **0.81 (LR)** | **0.59** | **THẮNG (p=0.0001)** |
| Log-level + trees | 2.8–3.7 | >2 | sụp đổ (không ngoại suy được) |
| Atkeson-Ohanian | 0.8112 | 0.595 | thắng |
| ARIMA(BIC) | 0.7896 | 0.579 | thắng |

→ **Hamilton decomposition sai khớp với h=1** (trend bỏ lỡ 5 tháng thông tin gần nhất); Δlog là không gian đúng. Tree models trên log-level thất bại như Januschowski et al. (2022) dự đoán.

### 3.2 h=6, filter-horizon-matched — "sân nhà của Hamilton"

Hamilton h=6 thắng NaiveRW6 áp đảo (U2 0.57–0.79, DM p<0.0001); Warper giúp RF (4.67→4.01, p=0.07). Nhưng ARIMA6 (2.93) và Δlog-direct (3.55) vẫn tốt hơn. → Horizon-matching cứu được decomposition nhưng chưa đủ thắng benchmark.

### 3.3 Augmentation — câu trả lời cho RQ chính "khi nào giúp/hại?"

| Regime | Tác động của augmentation | Bằng chứng |
|---|---|---|
| Pipeline yếu/sai khớp (Hamilton h=1) | Giúp NHẤT QUÁN, có ý nghĩa | mild-chaos: LR p=0.0026, XGB p=0.0246 (P5rt) |
| Pipeline mạnh + đủ dữ liệu (Δlog full) | Trung tính (không hại) | E1: p 0.34–0.95 |
| **Pipeline mạnh + THIẾU dữ liệu (Δlog 120 tháng)** | **GIÚP MẠNH, đúng thứ tự nhân quả** | E3: sync/mild/5x — LR p=0.0025, XGB p=0.0055, RF p=0.047 |
| Cường độ mạnh (α∼U(0.5,3), Δθ lớn) | Hại hoặc trung tính ở mọi nơi | E3 strong: DM dương (xấu đi); khớp Dominant Shuffle (arXiv) |

### 3.4 Kết quả vàng (headline result)

**E3, mild intensity, 5 copies, XGBoost**: RMSE theo mức bảo toàn nhân quả:

```
Sync (bảo toàn chính xác)  0.7790  ★ < ARIMA full-history 0.7896
Warper (bảo toàn tỷ lệ)    0.8066
Chaos (phá vỡ)             0.8187
Baseline (không augment)    0.8776
```

Cùng thứ tự cho RF (0.784 < 0.801 < 0.829 < 0.898). **Giả thuyết trung tâm được xác nhận: mức độ bảo toàn cấu trúc nhân quả quyết định giá trị của augmentation — ở đúng regime lý thuyết dự đoán (data-scarce, learner phi tuyến, cường độ nhẹ).**

## 4. Đóng góp bài báo (cập nhật sau Phase A)

1. **Eco-FreqAug taxonomy**: 3 kịch bản phổ xếp theo trục bảo toàn nhân quả + chứng minh cross-spectrum (Phụ lục A) + kiểm chứng số học (P6c).
2. **Kết quả điều kiện hóa**: augmentation giúp ⇔ (data-scarce ∨ model sai khớp) ∧ cường độ nhẹ; thứ tự lợi ích đúng theo causality-preservation cho nonlinear learners. Mở rộng Dominant Shuffle/Bandara sang macro tabular ML.
3. **Phương pháp luận đánh giá**: chứng minh thực nghiệm rằng (full-sample filtering + trend extrapolation + fixed window) thổi phồng hiệu năng decomposition-pipeline (RMSE 1.14 ảo so với 1.99 thật); đề xuất real-time refit + direct trend computation.
4. **Filter-horizon matching**: trend Hamilton h là dự báo được TẠI horizon h — dùng h=1 với filter h=6 là sai khớp cấu trúc; matched h=6 đảo ngược kết quả vs naive.
5. **Modeling-space ablation**: bằng chứng FRED-MD rằng Δlog ≫ Hamilton-cycle ≫ log-level cho tabular ML ở h=1.

## 5. Trung thực học thuật — những điều PHẢI báo cáo

- Hamilton-cycle pipeline (đề xuất ban đầu) KHÔNG cạnh tranh được với ARIMA/Δlog ở h=1 khi đánh giá đúng chuẩn real-time. Bài báo phải nói thẳng điều này.
- Augmentation KHÔNG giúp khi dữ liệu đầy đủ và pipeline đúng (E1) — claim phải được điều kiện hóa.
- OOS window 2021–2026 chứa giai đoạn lạm phát bất thường hậu-COVID; kết quả có thể regime-dependent (limitation).
- E3 chỉ thử 1 cỡ cửa sổ (120 tháng); nên thử thêm 90/180 trong revision nếu reviewer yêu cầu (curve "augmentation benefit vs data size").
- Số liệu FRED-MD dùng vintage hiện tại, không phải real-time vintages (limitation chuẩn của literature).
