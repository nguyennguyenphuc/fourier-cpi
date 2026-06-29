# Giải thích Toàn diện Dự án: Fourier-Domain Data Augmentation cho Dự báo CPI

*Tài liệu dành cho người mới bắt đầu — giải thích từ đầu đến cuối mọi khía cạnh của dự án, từ những khái niệm cơ bản nhất*

---

## Mục lục

1. [Tổng quan dự án — Bao gồm CPI là gì, ML là gì](#1-tổng-quan-dự-án)
2. [Dữ liệu — 13 biến FRED-MD](#2-dữ-liệu)
3. [Biến đổi dữ liệu — Log, Level, Dlog](#3-biến-đổi-dữ-liệu)
4. [Bộ lọc Hamilton — Tách trend khỏi cycle](#4-bộ-lọc-hamilton)
5. [Phổ tần số và FFT — Chuyển từ thời gian sang tần số](#5-phổ-tần-số-và-fft)
6. [Augmentation miền tần số — 5 scenarios chi tiết](#6-augmentation-miền-tần-số)
7. [Mô hình học máy — LR, RF, XGB](#7-mô-hình-học-máy)
8. [Thiết kế đánh giá — Rolling-origin, RMSE, kiểm định](#8-thiết-kế-đánh-giá)
9. [Tất cả thí nghiệm đã chạy — P, E, C series](#9-tất-cả-thí-nghiệm-đã-chạy)
10. [Kết quả chính và con số quan trọng](#10-kết-quả-chính-và-con-số-quan-trọng)
11. [Code và cách chạy](#11-code-và-cách-chạy)
12. [Bảng thuật ngữ đầy đủ](#12-bảng-thuật-ngữ-đầy-đủ)

---

## 1. Tổng quan dự án

### 1.1 CPI là gì?

**CPI (Consumer Price Index)** — Chỉ số Giá tiêu dùng — là con số đo lường **mức giá trung bình** của một "giỏ hàng" hàng hóa và dịch vụ mà người tiêu dùng mua sắm hàng ngày.

**Ví dụ đời thường**: Giả sử bạn đi siêu thị mỗi tháng. Tháng 1/2024, giỏ hàng của bạn (gạo, thịt, rau, xăng, điện, nước...) tốn 10 triệu đồng. Tháng 1/2025, cùng giỏ hàng đó tốn 10.5 triệu đồng. Vậy CPI tăng 5% — nghĩa là **lạm phát** là 5%.

**Tại sao CPI quan trọng?**
- Ngân hàng trung ương (Fed) dùng CPI để quyết định **lãi suất**: CPI cao → tăng lãi suất → CPI giảm
- Chính phủ dùng CPI để điều chỉnh **lương tối thiểu, trợ cấp xã hội**
- Doanh nghiệp dùng CPI để **lập kế hoạch giá cả**
- Nhà đầu tư dùng CPI để **dự đoán lãi suất** → ảnh hưởng chứng khoán, trái phiếu

**Dự báo CPI** = dự đoán CPI sẽ là bao nhiêu trong tháng tới. Nếu dự báo đúng → ra quyết định chính xác hơn.

### 1.2 Machine Learning (ML) là gì?

**Machine Learning** = máy tính **tự học quy luật** từ dữ liệu, thay vì con người viết luật.

**Ví dụ**: Bạn muốn dự đoán giá nhà. Cách truyền thống: con người viết công thức `giá = diện tích × đơn giá + số phòng × hệ số`. Cách ML: cho máy tính xem 10,000 căn nhà đã bán (diện tích, số phòng, vị trí, giá bán) → máy tự tìm ra quy luật.

**3 mô hình ML trong dự án này:**

| Mô hình | Cách hoạt động (đơn giản hóa) | Ví dụ đời thường |
|---------|-------------------------------|-----------------|
| **Linear Regression (LR)** | Vẽ đường thẳng đi qua các điểm dữ liệu | "CPI tháng sau ≈ CPI tháng này × 1.005" |
| **Random Forest (RF)** | Bỏ phiếu của 200 "cây quyết định" | 200 chuyên gia bỏ phiếu, ai nhiều phiếu thắng |
| **XGBoost (XGB)** | Học từ sai lầm của cây trước | Chuyên gia 1 đoán sai → chuyên gia 2 tập trung chỗ sai đó |

**Tại sao dùng ML thay vì mô hình kinh tế truyền thống?**
- Mô hình kinh tế truyền thống (ARIMA, VAR) giả sử dữ liệu có dạng cố định (tuyến tính, phân phối chuẩn)
- ML không giả sử gì — tự học bất kỳ pattern nào trong dữ liệu
- Nhưng ML cần **nhiều dữ liệu** — đây là lý do cần augmentation

### 1.3 Data Augmentation là gì?

**Data augmentation** = tạo thêm dữ liệu huấn luyện **giả** từ dữ liệu **thật**, bằng cách biến đổi hợp lý.

**Ví dụ trong computer vision**: Bạn có 1,000 ảnh mèo. Để tăng lên 10,000 ảnh:
- Lật ngang: mèo quay trái → quay phải
- Xoay 15°: mèo nghiêng đầu
- Crop: cắt một phần ảnh
- Điều sáng: ảnh sáng hơn/tối hơn

**Ví dụ trong chuỗi thời gian** (dự án này): Bạn có chuỗi CPI 120 tháng. Để tạo thêm dữ liệu:
- Thay đổi biên độ: lạm phát mạnh hơn 20% (α = 1.2)
- Thay đổi pha: suy thoái đến sớm hơn 1 tháng (Δθ shift)
- Co dãn thời gian: chu kỳ kinh doanh nhanh hơn 5% (β = 0.95)

**Câu hỏi cốt lõi**: Biến đổi như thế nào để dữ liệu giả vẫn **thực tế** (giữ nguyên quy luật kinh tế) nhưng **đa dạng** (tạo ra tình huống mới)?

### 1.4 Dự án này làm gì?

Dự án nghiên cứu: **Khi nào augmentation giúp dự báo CPI? Và augmentation phải bảo toàn điều gì?**

Cụ thể:
1. Lấy dữ liệu CPI + 12 biến kinh tế khác (1978-2026)
2. Tách trend/cycle bằng Hamilton filter
3. Tạo dữ liệu augmentation bằng cách thao tác trên phổ tần số
4. Huấn luyện 3 mô hình ML (LR, RF, XGB)
5. Đánh giá trên 60 tháng gần nhất (2021-2026)
6. So sánh: có augmentation vs không augmentation

### 1.5 Kết quả chính (4 phát hiện)

1. **Thiết kế đánh giá chi phối kết quả**: Nếu bạn lọc dữ liệu sai (dùng thông tin tương future), RMSE trông thấp hơn gần gấp đôi. Sửa lại → RMSE tăng đúng mức thật.

2. **Augmentation giúp khi dữ liệu khan hiếm**: Với chỉ 120 tháng dữ liệu huấn luyện, augmentation cải thiện có ý nghĩa cả 3 mô hình. Nhưng khi đủ dữ liệu (~570 mẫu), augmentation không giúp.

3. **Cơ chế thật là noise-band shuffle**: Ban đầu giả thuyết augmentation phải bảo toàn "causal structure" của chu kỳ kinh doanh. Kết quả: SAI. Thứ tự bảo toàn nhân quả KHÔNG sống sót qua lặp lại. Cơ chế thật = xáo trộn pha đồng bộ dải nhiễu.

4. **Phổ beats miền thời gian**: Phương pháp augmentation miền tần số (của dự án) thắng phương pháp miền thời gian (moving block bootstrap, jittering).

---

## 2. Dữ liệu

### 2.1 Nguồn dữ liệu

- **Cơ sở dữ liệu**: FRED-MD (Federal Reserve Economic Data for Macroeconomic Diagnostics)
- **Tác giả**: McCracken & Ng (2016) — bộ dữ liệu chuẩn cho nghiên cứu kinh tế vĩ mô ML
- **Tần số**: Monthly (hàng tháng)
- **Thời gian**: Tháng 1/1978 → Tháng 3/2026 = **579 quan sát**
- **Vintage**: Dữ liệu hiện tại (current vintage) — bản mới nhất, không xử lý revisions

### 2.2 Biến đích (Target)

**CPIAUCSL** = Consumer Price Index for All Urban Consumers

Đây là biến chúng ta muốn dự báo. Giá trị ví dụ:
- Tháng 1/1978: 62.5 (giá cơ sở)
- Tháng 1/2000: 168.8
- Tháng 1/2020: 258.7
- Tháng 3/2026: ~300 (ước tính)

### 2.3 13 biến đầu vào

Dự án dùng 13 biến kinh tế để dự báo CPI. Chúng được chia thành 2 nhóm:

**Nhóm 1: 9 biến lấy Log (biến có tính chất nhân)**

| # | Mã | Tên đầy đủ | Giải thích đơn giản |
|---|-----|-----------|---------------------|
| 1 | CPIAUCSL | Chỉ số giá tiêu dùng | Giá trung bình hàng hóa |
| 2 | M2SL | Cung tiền M2 | Tổng tiền trong nền kinh tế |
| 3 | TWEXAFEGSMTHx | Tỷ giá hối đoái thực | Giá USD so với ngoại tệ |
| 4 | WPSFD49207 | Giá PPI thành phẩm | Giá bán buôn sản phẩm hoàn chỉnh |
| 5 | WPSID61 | Giá PPI nguyên liệu | Giá bán buôn nguyên liệu thô |
| 6 | OILPRICEx | Giá dầu thô | Giá dầu Brent |
| 7 | PPICMM | Giá hàng hóa PPI | Giá nguyên liệu công nghiệp |
| 8 | CES2000000008 | Việc làm sản xuất | Số người làm trong ngành sản xuất |
| 9 | PERMIT | Giấy phép xây dựng | Số giấy phép xây nhà mới |

**Tại sao 9 biến này lấy Log?**

Các biến như CPI, M2, giá dầu có tính chất **nhân** (multiplicative). Nghĩa là:
- CPI tăng từ 100 lên 110 (+10%) khác với
- CPI tăng từ 200 lên 220 (+10%)
- Cả hai đều tăng 10%, nhưng mức tăng tuyệt đối khác nhau (10 vs 20)

Khi lấy Log: log(110) - log(100) = 0.0953; log(220) - log(200) = 0.0953. Bây giờ cả hai đều bằng nhau! Log biến tính chất nhân thành tính chất cộng, phù hợp cho mô hình tuyến tính.

**Nhóm 2: 4 biến giữ Level (biến đã là tỷ lệ/chỉ số)**

| # | Mã | Tên đầy đủ | Giải thích đơn giản |
|---|-----|-----------|---------------------|
| 10 | FEDFUNDS | Lãi suất quỹ liên bang | Lãi suất Fed đặt (%/năm) |
| 11 | UNRATE | Tỷ lệ thất nghiệp | % người thất nghiệp |
| 12 | CUMFNS | Tỷ lệ sử dụng năng lực | % nhà máy đang hoạt động |
| 13 | UMCSENTx | Tâm lý tiêu dùng | Chỉ số niềm tin người tiêu dùng |

**Tại sao 4 biến này giữ Level?**

FEDFUNDS đã là % (ví dụ 5.25%), UNRATE đã là % (ví dụ 3.7%). Chúng không có tính chất nhân — tăng từ 3% lên 4% (tăng 33%) khác với tăng từ 10% lên 11% (tăng 10%). Không cần lấy Log.

### 2.4 File dữ liệu

- `CPI_Features_data_Final.csv` — 52 KB, 579 hàng × 14 cột (13 biến + 1 cột ngày `sasdate`)
- `data/fredmd_full.csv` — 660 KB, bảng FRED-MD gốc đầy đủ (không dùng trực tiếp)

---

## 3. Biến đổi dữ liệu — Log, Level, Dlog

### 3.1 Level (giá trị gốc)

**Level** = giá trị nguyên gốc của biến.

Ví dụ CPI:
- Tháng 1/2020: 258.7
- Tháng 2/2020: 258.1
- Tháng 3/2020: 258.1

### 3.2 Log (logarithm tự nhiên)

**Log** = lấy logarithm cơ số e (≈ 2.718) của giá trị.

Ví dụ CPI:
- Tháng 1/2020: log(258.7) = 5.556
- Tháng 2/2020: log(258.1) = 5.553
- Tháng 3/2020: log(258.1) = 5.553

**Tại sao dùng Log?**

1. **Biến đổi tính chất nhân thành cộng**: Như giải thích ở trên, % thay đổi trở thành hiệu Log
2. **Làm mịn dao động lớn**: CPI dao động ±0.5% mỗi tháng → Log dao động ±0.005 — dễ học hơn
3. **Chuẩn hóa thang đo**: CPI ~258, FEDFUNDS ~5, UNRATE ~4 — rất khác nhau. Log đưa về cùng thang (~5.5 vs ~1.6 vs ~1.4)

### 3.3 Dlog (Δlog = log-return)

**Dlog** = hiệu Log giữa hai thời điểm liên tiếp = `log(t) - log(t-1)`

Ví dụ CPI:
- Tháng 1/2020: log(258.7) = 5.556
- Tháng 2/2020: log(258.1) = 5.553
- Dlog = 5.553 - 5.556 = **-0.003**

**Ý nghĩa**: Dlog ≈ % thay đổi. Dlog = -0.003 ≈ CPI giảm 0.3% từ tháng 1 sang tháng 2.

**Tại sao dùng Dlog?**

1. **Loại bỏ trend**: CPI luôn tăng theo thời gian (trend). Dlog chỉ còn dao động quanh 0 (cycle)
2. **Tính dừng (stationary)**: Giá trị CPI gốc KHÔNG dừng (mean và variance thay đổi theo thời gian). Dlog DỪNG (mean ≈ 0, variance ổn định)
3. **Mô hình ML cần tính dừng**: Tree learners (RF, XGB) không thể học từ chuỗi có trend liên tục tăng

**Tóm tắt sự khác biệt:**

| Biến đổi | Ví dụ CPI tháng 1→2/2020 | Khi nào dùng |
|----------|--------------------------|---------------|
| Level | 258.7 → 258.1 | Khi biến đã là % (FEDFUNDS, UNRATE) |
| Log | 5.556 → 5.553 | Khi biến có tính chất nhân (CPI, M2) |
| Dlog | 5.553 - 5.556 = -0.003 | Khi cần loại bỏ trend (chuẩn bị cho ML) |

### 3.4 Chuỗi dừng (Stationary) là gì?

**Chuỗi dừng** = chuỗi thời gian có **trung bình** và **phương sai** không thay đổi theo thời gian.

**Ví dụ dừng**: Nhiệt độ Hà Nội theo tháng — trung bình ~25°C, dao động ±10°C quanh trung bình, KHÔNG tăng dần theo thời gian.

**Ví dụ KHÔNG dừng**: CPI — trung bình tăng liên tục (62.5 năm 1978 → 300 năm 2026). Không có "mức trung bình cố định".

**Tại sao cần dừng?** Mô hình ML học quy luật từ dữ liệu quá khứ. Nếu dữ liệu có trend tăng liên tục, mô hình sẽ dự báo giá trị cao hơn tất cả mẫu huấn luyện → sai. Dữ liệu dừng → mô hình học dao động quanh mean → dự báo chính xác hơn.

### 3.5 Kiểm định tính dừng

Dự án dùng 4 kiểm định để kiểm tra tính dừng:

| Kiểm định | H₀ (giả thuyết không) | Kết quả mong đợi |
|-----------|----------------------|-----------------|
| ADF (Augmented Dickey-Fuller) | Có unit root (KHÔNG dừng) | Reject H₀ → DỪNG |
| Phillips-Perron | Có unit root | Reject H₀ → DỪNG |
| DF-GLS | Có unit root | Reject H₀ → DỪNG |
| KPSS | DỪNG | Accept H₀ → DỪNG |

**Quy tắc**: Pass nếu ≥3/4 kiểm định đồng ý là dừng.

---

## 4. Bộ lọc Hamilton — Tách trend khỏi cycle

### 4.1 Tại sao cần tách?

CPI = Trend (xu hướng dài hạn) + Cycle (dao động ngắn hạn)

- **Trend**: CPI luôn tăng ~2-3%/năm do lạm phát cơ cấu
- **Cycle**: CPI dao động quanh trend — có lúc cao hơn (lạm phát), có lúc thấp hơn (giảm phát)

Nếu cho mô hình ML học trực tiếp từ CPI (level), mô hình sẽ **không ngoại suy được** vì tất cả giá trị test đều cao hơn giá trị train (CPI luôn tăng).

Giải pháp: **Tách trend, chỉ dự báo cycle**. Cycle dao động quanh 0 → mô hình có thể học.

### 4.2 Hamilton filter là gì?

Hamilton filter (Hamilton, 2018) là một bộ lọc hồi quy một phía. "Một phía" nghĩa là tại thời điểm t, chỉ dùng dữ liệu từ quá khứ (không dùng future).

**Công thức:**
```
y_t = β₀ + β₁·y_{t-h} + β₂·y_{t-h-1} + ... + β_p·y_{t-h-p+1} + u_t
```

**Giải thích từng thành phần:**
- `y_t`: Giá trị chuỗi tại thời điểm t (ví dụ: log CPI tháng 1/2020)
- `h=6`: Nhìn trước 6 tháng — dùng giá trị từ 6 tháng trước
- `p=4`: Dùng 4 giá trị lag liên tiếp (t-6, t-7, t-8, t-9)
- `β₀, β₁, ..., β_p`: Hệ số hồi quy — ước lượng bằng OLS (bình phương tối thiểu)
- `u_t`: Phần dư = **cycle** (thành phần chu kỳ)
- `ŷ_t` = β₀ + β₁·y_{t-h} + ... = **trend** (thành phần xu hướng)

### 4.3 Ví dụ số cụ thể

Giả sử bạn muốn tính cycle cho tháng 1/2020 (t = tháng 1/2020):

- h=6, p=4 → cần y_{t-6}, y_{t-7}, y_{t-8}, y_{t-9}
- t-6 = tháng 7/2019: log CPI = 5.548
- t-7 = tháng 6/2019: log CPI = 5.545
- t-8 = tháng 5/2019: log CPI = 5.543
- t-9 = tháng 4/2019: log CPI = 5.540

Hồi quy: y_t = β₀ + β₁·5.548 + β₂·5.545 + β₃·5.543 + β₄·5.540

Giả sử ước lượng: ŷ_t = 5.554 (trend)

Thực tế: y_t = 5.556 (log CPI tháng 1/2020)

Cycle = y_t - ŷ_t = 5.556 - 5.554 = **0.002** (CPI cao hơn trend một chút)

### 4.4 RAW_OFFSET = 9

Khi chạy Hamilton filter với h=6, p=4, **9 quan sát đầu tiên bị mất** vì không đủ dữ liệu lịch sử:
- Quan sát đầu tiên có cycle: t = 10 (vì cần t-9 = t=1)
- RAW_OFFSET = h + p - 1 = 6 + 4 - 1 = 9

### 4.5 Tại sao phải ước lượng real-time?

**Vấn đề**: Nếu bạn ước lượng β trên toàn bộ 579 quan sát, rồi dùng β đó để tính cycle tại mỗi thời điểm → bạn đang **dùng thông tin tương lai** (look-ahead bias). Tại thời điểm t=100, β được ước lượng bao gồm cả dữ liệu từ t=101 đến t=579.

**Giải pháp**: Tại mỗi thời điểm dự báo, chỉ dùng dữ liệu đến thời điểm đó để ước lượng β. Gọi đây là `hamilton_realtime()`.

**Hậu quả**: Full-sample filtering + trend extrapolation **đánh RMSE thấp hơn gần gấp đôi** so với real-time. Đây là phát hiện quan trọng nhất (§5.2).

### 4.6 Tham số h=6, p=4

- **h=6**: Hamilton (2018) gốc dùng h=8 cho dữ liệu **quý** GDP. Chuyển sang **tháng**: h=6 (gần hơn, vì tháng có ít thông tin hơn quý)
- **p=4**: Số lag hồi quy. Hamilton gốc dùng p=4 cho quý → giữ nguyên cho tháng

**Kết quả thí nghiệm E7**: h=6,p=4 thực ra là **xấu nhất** trong lưới h∈{6,12,24} × p∈{4,8,12}. Mỗi mô hình thích h khác nhau: XGB→h=6, RF→h=12, LR→h=24. Nhưng p=8 luôn tốt hơn p=4.

---

## 5. Phổ tần số và FFT — Chuyển từ thời gian sang tần số

### 5.1 Biến đổi Fourier (FFT) là gì?

**Ý tưởng cốt lõi**: Mọi tín hiệu thời gian đều có thể **phân tích thành tổng các sóng sin và cos** ở các tần số khác nhau.

**Ví dụ đời thường**: Giọng nói của bạn là một sóng âm phức tạp. Khi bạn nói "A", FFT tách nó thành:
- Tần số thấp (giọng trầm): ~100-200 Hz — rung thanh quản
- Tần số trung (formant): ~500-2000 Hz — hình dạng miệng
- Tần số cao (nhiễu): >4000 Hz — hơi thở

**Áp dụng cho CPI**: Chuỗi CPI theo tháng cũng là một "tín hiệu". FFT tách nó thành:
- Tần số thấp (chu kỳ dài): trend dài hạn, chu kỳ kinh doanh 18-96 tháng
- Tần số trung (chu kỳ trung): biến động mùa vụ, chu kỳ ngắn
- Tần số cao (chu kỳ ngắn): nhiễu ngẫu nhiên

### 5.2 Công thức FFT

**Discrete Fourier Transform (DFT):**
```
F(k) = Σ_{t=0}^{N-1} x(t) · e^{-i2πkt/N}
```

**Giải thích:**
- `x(t)`: Tín hiệu gốc (chuỗi CPI cycle, N điểm)
- `F(k)`: Hệ số Fourier tại tần số k — **số phức** = biên độ × pha
- `N`: Số quan sát (120 cho cửa sổ WIN=120)
- `k`: Chỉ số tần số (0, 1, 2, ..., N/2)
- `e^{-i2πkt/N}`: Sóng sin/cos phức (xoay trong mặt phẳng phức)

**Kết quả**: Mảng N/2 số phức. Mỗi số phức chứa:
- **Biên độ** |F(k)|: Mạnh hay yếu tại tần số k
- **Pha** ∠F(k): Sóng bắt đầu ở đâu (độ lệch)

**FFT (Fast Fourier Transform)**: Thuật toán nhanh để tính DFT — từ O(N²) xuống O(N log N). Với N=120, nhanh hơn ~10 lần.

### 5.3 Băng tần kinh doanh (Business-Cycle Band)

Theo Baxter & King (1999), chu kỳ kinh doanh có **độ dài 18-96 tháng** (1.5-8 năm).

Trong cửa sổ WIN=120 tháng:
- Các tần số dương: k = 1, 2, ..., 60 (tổng 60 bins)
- Chu kỳ tương ứng = 120/k tháng

| k | Chu kỳ (tháng) | Chu kỳ (năm) | Băng tần |
|---|----------------|--------------|----------|
| 1 | 120 | 10.0 | Dưới BC band (rất dài) |
| 2 | 60 | 5.0 | **BC band** |
| 3 | 40 | 3.3 | **BC band** |
| 4 | 30 | 2.5 | **BC band** |
| 5 | 24 | 2.0 | **BC band** |
| 6 | 20 | 1.7 | **BC band** |
| 7 | 17.1 | 1.4 | **Noise band** |
| 8 | 15.0 | 1.25 | Noise band |
| ... | ... | ... | Noise band |
| 60 | 2.0 | 0.17 | Noise band |

**Kết luận:**
- **BC band**: k=2 đến k=6 = **5 bins dương**
- **Noise band**: k=7 đến k=60 = **54 bins dương**
- **Dưới BC band**: k=1 (không bao giờ thao tác — Hamilton filter đã gán cho trend)

### 5.4 Tại sao phân biệt BC band và noise band?

**Giả thuyết ban đầu**: Augmentation trên BC band (chu kỳ kinh doanh) mới là nhân tố giúp dự báo. Vì:
- Chu kỳ kinh doanh liên quan trực tiếp đến lạm phát
- Thao tác trên BC band tạo ra "lịch sử thay thế" — suy thoái sâu hơn, phục hồi nhanh hơn

**Kết quả thực tế**: SAI. BC-band-only operations **HẠI** Random Forest và XGB (p<.01). Noise band mới là nhân tố active.

**Giải thích**: Với kiến trúc lag ngắn (chỉ 15 tháng lag), mô hình ML **không thấy** chu kỳ 18-96 tháng. BC band enters training rows chỉ như một slowly-varying local level. Perturbing BC band barely moves the conditional distribution mà mô hình fits.

---

## 6. Augmentation miền tần số — 5 scenarios chi tiết

### 6.1 Quy trình augmentation chung (5 bước)

Giả sử bạn có chuỗi cycle 120 tháng (đã qua Hamilton filter):

```
Bước 1: Chuẩn hóa (z-score)
    Z = (X - mean(X)) / std(X)
    → Chuỗi mới có mean=0, std=1

Bước 2: FFT
    F = FFT(Z)  →  Mảng 120 số phức
    → Mỗi số phức = biên độ × e^{i·pha}

Bước 3: Thao tác trên BC band (tùy scenario)
    → Thay đổi biên độ/pha của bins k=2..6

Bước 4: Xáo trộn pha băng nhiễu (noise-band phase shuffle)
    → Thay đổi pha ngẫu nhiên của bins k=7..60
    → Giữ nguyên biên độ

Bước 5: IFFT → quay về miền thời gian
    Z_aug = IFFT(F_modified)
    X_aug = Z_aug * std(X) + mean(X)  (de-standardize)
```

### 6.2 Synchronizer (S) — "Đồng bộ hóa"

**Ví dụ đời thường**: Giả sử bạn có 13 người đi bộ (13 biến kinh tế). Synchronizer = **tất cả 13 người bước nhanh hơn 20% và bước lệch sang phải 1 quãng**. Mỗi người vẫn giữ nguyên khoảng cách tương đối với nhau (cross-spectrum preserved), nhưng tất cả đều thay đổi theo cùng một hướng.

**Thao tác kỹ thuật:**
- Chọn ngẫu nhiên **α** (hệ số biên độ) từ U(0.8, 1.2) — mild
- Chọn ngẫu nhiên **Δθ** (lệch pha) từ N(0, 0.25) — mild
- Áp dụng **cùng α và Δθ** cho **tất cả 13 biến** và **tất cả 5 bins BC band**

**Công thức:**
```
F_new(k) = |F(k)| · α · exp(i · (∠F(k) + Δθ))
```

**Tính chất quan trọng — Proposition 1:**
- Cross-spectrum giữa hai biến x, y: S_xy(k) = F_x(k) · F_y*(k)
- Sau Synchronizer: S_xy_new(k) = α² · S_xy(k) · exp(i · 0) = α² · S_xy(k)
- Cross-spectrum **chỉ nhân với hằng số α²** → normalized cross-spectrum **KHÔNG ĐỔI**
- Cross-correlation tại mọi lag **KHÔNG ĐỔI**

**Ý nghĩa**: Synchronizer tạo ra "lịch sử thay thế" — lạm phát mạnh hơn 20%, suy thoái đến sớm hơn 1 tháng — nhưng **quan hệ giữa các biến** (CPI vs lãi suất, CPI vs thất nghiệp) vẫn giữ nguyên.

### 6.3 Chaos (C) — "Hỗn loạn"

**Ví dụ đời thường**: 13 người đi bộ, nhưng **mỗi người bước nhanh/yếu khác nhau** và **bước lệch hướng khác nhau**. Người 1 bước nhanh 30% sang trái, người 2 bước chậm 10% sang phải, người 3 đứng yên... Khoảng cách giữa các người **thay đổi hoàn toàn**.

**Thao tác kỹ thuật:**
- Với **mỗi bin k** và **mỗi biến c**, chọn α_k riêng và Δθ_k riêng
- α_k ~ U(0.8, 1.2), Δθ_k ~ U(-0.5, 0.5) — mỗi bin/mỗi biến khác nhau

**Tính chất:**
- Cross-spectrum **BỊ PHÁ HỦY** — quan hệ giữa các biến thay đổi
- Lead-lag timing **BỊ PHÁ HỦY** — CPI dẫn FEDFUNDS bao nhiêu tháng bị xáo trộn
- Morphology **BỊ PHÁ HỦY** — hình thái chu kỳ thay đổi

**Vai trò**: Kiểm soát tiêu cực (negative control). Nếu Chaos cũng giúp dự báo → augmentation giúp vì lý do khác (không phải bảo toàn cấu trúc). Kết quả: Chaos **kém hơn** Synchronizer → cấu trúc có ý nghĩa.

### 6.4 Time-Warper (W) — "Co dãn thời gian"

**Ví dụ đời thường**: 13 người đi bộ, nhưng **tốc độ thời gian thay đổi** — có lúc thời gian trôi nhanh hơn (chu kỳ ngắn hơn), có lúc chậm hơn (chu kỳ dài hơn). Nhưng tất cả 13 người đều trải qua **cùng một sự co dãn thời gian** → khoảng cách tương đối giữa họ vẫn giữ nguyên.

**Thao tác kỹ thuật:**
- Chọn ngẫu nhiên β (hệ số co dãn) từ U(0.95, 1.05) — mild
- Co dãn trục tần số: bin k mới = bin k cũ / β
- Dùng cubic spline nội suy để tính biên độ/pha tại vị trí mới

**Tính chất:**
- Lead-lag ratio **ĐƯỢC BẢO TOÀN** — nếu CPI dẫn FEDFUNDS 3 tháng, sau warp vẫn dẫn 3 tháng
- Chu kỳ **THAY ĐỔI** — chu kỳ 40 tháng có thể变成 38 hoặc 42 tháng

### 6.5 Noiseonly — "Chỉ nhiễu"

**Ví dụ đời thường**: 13 người đi bộ bình thường (BC band giữ nguyên), nhưng **thời tiết thay đổi ngẫu nhiên** (noise band bị xáo trộn). Mùa vụ vẫn giữ, nhưng thời tiết hàng ngày khác đi.

**Thao tác kỹ thuật:**
- BC band (k=2..6): **KHÔNG thao tác** — giữ nguyên
- Noise band (k=7..60): xáo trộn pha ngẫu nhiên (giống Synchronizer)

**Vai trò**: Kiểm tra xem **noise-band shuffle alone** có đủ để cải thiện dự báo không. Kết quả: ĐỦ — noiseonly ≈ sync (Synchronizer).

### 6.6 Sync_nonoise — "Không nhiễu"

**Ví dụ đời thường**: 13 người đi bộ, **mùa vụ thay đổi** (BC band bị thao tác), nhưng **thời tiết giữ nguyên** (noise band KHÔNG xáo trộn).

**Thao tác kỹ thuật:**
- BC band (k=2..6): áp Synchronizer (α, Δθ chung)
- Noise band (k=7..60): **KHÔNG xáo trộn pha**

**Vai trò**: Kiểm tra xem **BC-band manipulation alone** có đủ không. Kết quả: KHÔNG ĐỦ — sync_nonoise ≈ null (không có augmentation).

### 6.7 Bảng so sánh 5 scenarios

| Scenario | BC band | Noise band | Cross-spectrum | Vai trò |
|----------|---------|------------|----------------|---------|
| **Synchronizer** | α+Δθ chung | Shuffle pha | **Bảo toàn** | Canonical |
| **Chaos** | α_k+Δθ_k riêng | Shuffle pha | **Phá hủy** | Negative control |
| **Time-Warper** | Co dãn β | Shuffle pha | **Bảo toàn** (gần đúng) | Alternative |
| **Noiseonly** | Giữ nguyên | Shuffle pha | **Bảo toàn** | Mechanism test |
| **Sync_nonoise** | α+Δθ chung | Giữ nguyên | **Bảo toàn** | Mechanism test |

### 6.8 FrAug — Baseline từ Chen et al. (2023)

#### FreqMask (Frequency Masking)

**Ví dụ đời thường**: Che mắt một phần bức tranh — bạn vẫn nhận ra tranh gì, nhưng thiếu chi tiết.

**Thao tác kỹ thuật:**
- Chọn ngẫu nhiên q% bins tần số
- Đặt biên độ của các bins đó thành 0 (che mất)
- q ∈ {0.05, 0.10, 0.15, 0.20, 0.30}

#### FreqMix (Frequency Mixing)

**Ví dụ đời thường**: Trộn hai bức tranh — lấy màu từ tranh A, hình dạng từ tranh B.

**Thao tác kỹ thuật:**
- Chọn ngẫu nhiên f% bins tần số
- Thay thế bins đó bằng bins từ MBB surrogate (bootstrap khối di động)
- f ∈ {0.10, 0.20, 0.30, 0.40}

### 6.9 Cường độ augmentation

| Tham số | Mild | Strong | Ý nghĩa |
|---------|------|--------|---------|
| α (biên độ) | U(0.8, 1.2) | U(0.5, 3.0) | Biên độ thay đổi ±20% vs ±150% |
| Δθ (pha) | N(0, 0.25) | N(0, 0.5) | Pha lệch ±0.25 rad vs ±0.5 rad |
| β (warp) | U(0.95, 1.05) | U(0.85, 1.15) | Tốc độ ±5% vs ±15% |

**Kết quả**: Mild tốt hơn Strong. Augmentation quá mạnh **phá hủy tín hiệu** — dữ liệu giả trở nên quá khác dữ liệu thật.

---

## 7. Mô hình học máy — LR, RF, XGB

### 7.1 Linear Regression (LR) — Hồi quy tuyến tính

**Cách hoạt động**: Vẽ đường thẳng (hoặc mặt phẳng) đi qua các điểm dữ liệu.

**Công thức**: `y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ`

**Ví dụ**: CPI tháng sau ≈ 0.5 × CPI tháng này + 0.3 × FEDFUNDS + 0.2 × UNRATE + ...

**Ưu điểm**: Đơn giản, nhanh, có thể **ngoại suy** (dự báo ngoài phạm vi train)

**Nhược điểm**: Giả sử quan hệ tuyến tính — nếu thực tế phi tuyến → sai

### 7.2 Random Forest (RF) — Rừng ngẫu nhiên

**Cách hoạt động**: Tạo 200 "cây quyết định" ngẫu nhiên, mỗi cây học một phần dữ liệu, rồi **bỏ phiếu**.

**Ví dụ cây quyết định:**
```
Nếu CPI_dlog > 0.01:
    Nếu FEDFUNDS > 5%:
        Dự báo: CPI tăng mạnh
    Ngược lại:
        Dự báo: CPI tăng nhẹ
Ngược lại:
    Dự báo: CPI giảm
```

200 cây khác nhau → bỏ phiếu → kết quả cuối.

**Tham số:**
- `n_estimators=200`: 200 cây
- `max_depth=5`: Mỗi cây sâu tối đa 5 tầng (giới hạn phức tạp)

**Ưu điểm**: Không giả sử tuyến tính, tự học pattern phức tạp

**Nhược điểm**: **Không thể ngoại suy** — dự báo luôn trong phạm vi giá trị train

### 7.3 XGBoost (XGB) — Gradient Boosting

**Cách hoạt động**: Học **tuần tự** — cây 1 học trước, cây 2 học từ **sai lầm** của cây 1, cây 3 học từ sai lầm của cây 2...

**Ví dụ:**
- Cây 1 dự báo CPI = 298, thực tế = 300 → sai số = +2
- Cây 2 tập trung dự báo sai số +2 → dự báo +1.5
- Cây 3 tập trung dự báo sai số +0.5 → dự báo +0.3
- Tổng: 298 + 1.5 + 0.3 = 299.8 (gần đúng!)

**Tham số:**
- `n_estimators=300`: 300 cây
- `max_depth=4`: Mỗi cây sâu tối đa 4 tầng
- `learning_rate=0.05`: Mỗi cây đóng góp 5% (tránh overfitting)
- `subsample=0.8`: Mỗi cây chỉ học 80% mẫu (ngẫu nhiên)
- `colsample_bytree=0.8`: Mỗi cây chỉ dùng 80% đặc trưng

**Ưu điểm**: Mạnh nhất, tự học pattern phức tạp

**Nhược điểm**: Dễ overfitting nếu không giới hạn max_depth

### 7.4 Đặc trưng (Features)

**SBIC stepwise selection**: Chọn lag tự động bằng tiêu chí Bayesian Information Criterion.

Ví dụ đặc trưng được chọn:
- `CPIAUCSL_lag1`: CPI tháng trước
- `CPIAUCSL_lag2`: CPI 2 tháng trước
- `FEDFUNDS_lag1`: Lãi suất tháng trước
- `UNRATE_lag3`: Thất nghiệp 3 tháng trước
- ... tổng ~15-20 đặc trưng

---

## 8. Thiết kế đánh giá — Rolling-origin, RMSE, kiểm định

### 8.1 Rolling-origin evaluation

```
Thời gian:  1978 ──────────────────────────────── 2026
            |     Training window (120 tháng)     | OOS |
            |◄────────────────────────────────────►|◄───►|
                                                    t=1 (tháng 4/2021)

            |     Training window (120 tháng)      |OOS|
            |◄─────────────────────────────────────►|◄─►|
                                                     t=2 (tháng 5/2021)
            ...
                                                     t=60 (tháng 3/2026)
```

**60 gốc OOS**: Tháng 4/2021 → Tháng 3/2026

**Tại mỗi gốc t:**
1. Lấy dữ liệu từ đầu đến t-1 (cửa sổ 120 tháng cuối)
2. Augmentation: tạo 1-20 bản sao synthetic
3. Huấn luyện mô hình trên dữ liệu (gốc + augmented)
4. Dự báo giá trị tại t
5. So sánh với giá trị thực → tính RMSE

### 8.2 RMSE

**RMSE = Root Mean Squared Error** = Căn bậc hai của trung bình bình phương sai số.

```
RMSE = √(mean((y_thực - y_dự_báo)²))
```

**Ví dụ**: 5 dự báo: 298, 299, 300, 301, 302. Thực tế: 299, 300, 301, 300, 301.
- Sai số: -1, -1, -1, +1, +1
- Bình phương: 1, 1, 1, 1, 1
- Trung bình: 1
- RMSE = √1 = **1.0** (CPI points)

**RMSE trên thang giá gốc**: Dự án tính RMSE trên CPI index level (ví dụ 298.5), không phải log-return.

### 8.3 Kiểm định thống kê

**Diebold-Mariano (DM) test**: So sánh 2 mô hình — H₀: cả hai equally good. Nếu p<0.05 → mô hình 1 tốt hơn mô hình 2.

**Clark-West (CW) test**: Như DM nhưng cho **mô hình lồng nhau** (nested models). Ví dụ: so sánh augmented model (có thêm features) vs baseline model (subset features).

**Holm adjustment**: Khi so sánh nhiều mô hình cùng lúc (9 ô × 3 learners = 27 so sánh), cần hiệu chỉnh để tránh false positive. Holm = giảm ngưỡng p-value theo thứ tự.

**Bootstrap CI**: Resample 1000 lần → tính CI 95%. Nếu CI không chứa 0 → có ý nghĩa thống kê.

**Permutation test**: Xáo trộn ngẫu nhiên nhãn "augmented vs not" → nếu RMSE thực tốt hơn 95% RMSE_perm → augmentation có tác dụng thực sự.

---

## 9. Tất cả thí nghiệm đã chạy

### 9.1 Phase A — Thí nghiệm ban đầu (P1-P6)

| Thí nghiệm | Mục đích | Kết quả chính |
|------------|----------|---------------|
| **P1** | Kiểm định tính dừng | 13/13 biến dừng (≥3/4 tests) |
| **P2** | Cửa sổ cố định | Full-sample leakage: RMSE thấp hơn ~2× |
| **P3** | Rolling origin real-time | Real-time RMSE cao hơn (đúng hơn) |
| **P4** | Không gian mô hình hóa | Tree learners sụp đổ trên log levels |
| **P5** | Độ nhạy cường độ | Mild tốt hơn strong |
| **P6** | Bảo toàn cross-spectrum | Synchronizer bảo toàn cross-correlation |

### 9.2 Phase B — Replication & Mechanism (E1-E4)

| Thí nghiệm | Mục đích | Kết quả chính |
|------------|----------|---------------|
| **E1** | Δlog augmentation (full sample) | NULL — không giúp khi đủ dữ liệu |
| **E2** | Hamilton h=6 filter-matched | Có ích trong không gian Hamilton |
| **E3** | Dữ liệu khan hiếm (WIN=120) | Giúp mạnh nhất ở regime khan hiếm |
| **E4a** | 20-seed replication | Ordering dissolved — không scenario nào thắng rõ |
| **E4b** | Window ladder | Gain giảm khi cửa sổ dài ra |
| **E4c** | External baselines | MBB/jittering thất bại; FreqMask/Mix partially work |
| **E4d** | Mechanism arms | noiseonly ≈ sync; sync_nonoise ≈ null |
| **E4e** | Benchmark DM tests | "Matches" ARIMA, không "beats" |
| **E4f** | Target thứ 2 (PPI) | NULL — effect không transfer |
| **E4g** | Holm/CW inference | Strongest cells survive Holm |

### 9.3 Phase C — Optimization (C1-C6)

| Thí nghiệm | Mục đích | Kết quả chính |
|------------|----------|---------------|
| **C1** | Forecast combination | Không thắng ARIMA |
| **C2** | Hybrid residual | Không thắng ARIMA |
| **C35** | Multi-horizon + 116 biến | CW p=.017-.051 (confirmed) |
| **C4** | Noise-band tuning | Không cải thiện显著 |
| **C6** | Hyperparameter tuning | Không突破 "tường 0.79" |

### 9.4 Re-review Additions (E5-E8)

| Thí nghiệm | Mục đích | Kết quả chính |
|------------|----------|---------------|
| **E5** | FrAug parameter sweep | Max spread 0.039; Synchronizer advantage holds |
| **E6** | Band-selective ablation | BC-band HURTS RF/XGB (p<.01) |
| **E7** | Hamilton h×p sensitivity | h=6,p=4 = worst; best depends on learner |
| **E8a** | Permutation test | p=.02 — FFT structure drives gain |
| **E8b** | Bootstrap CI | All CIs positive |
| **E8c** | Stream convergence | Converges by S=20 |

---

## 10. Kết quả chính và con số quan trọng

### 10.1 Baseline (không augmentation)

| Mô hình | noaug RMSE | Ý nghĩa |
|---------|------------|---------|
| LR | 0.8596 | Sai số ~0.86 CPI points |
| RF | 0.8914 | Sai số ~0.89 CPI points |
| XGB | 0.8601 | Sai số ~0.86 CPI points |

### 10.2 Augmentation sync_mild (20 streams)

| Mô hình | sync_mild RMSE | ΔRMSE | % Cải thiện |
|---------|---------------|-------|-------------|
| LR | 0.8402 | -0.0194 | -2.3% |
| RF | 0.8595 | -0.0319 | -3.5% |
| XGB | 0.8481 | -0.0120 | -1.4% |

### 10.3 E6: BC-band HẠI tree models

| Arm | LR p-value | RF p-value | XGB p-value |
|-----|-----------|-----------|-------------|
| freqmask_bc | .974 | **<.001** ❌ | **.011** ❌ |
| freqmix_bc | .346 | **.007** ❌ | .094 |
| sync_mild | **<.001** ✅ | **.004** ✅ | .413 |

### 10.4 E7: h=6,p=4 là XẤU NHẤT

| h\p | p=4 | p=8 | p=12 |
|-----|-----|-----|------|
| h=6 | 0.8481 | **0.8241** (XGB best) | 0.8372 |
| h=12 | 0.8430 | 0.8308 | 0.8323 |
| h=24 | 0.8418 | 0.8345 | 0.8243 |

### 10.5 E8a: Permutation p=.02

- sync_mild XGB: RMSE_actual=0.846, null_mean=0.878, **p=.02**
- noaug XGB: RMSE_actual=0.860, null_mean=0.878, p=.102

---

## 11. Code và cách chạy

### 11.1 Cấu trúc thư mục

```
Fourier CPI/
├── CPI_Features_data_Final.csv     # Dữ liệu đầu vào
├── phase_a/
│   ├── pipeline_core.py            # Code lõi (492 dòng)
│   ├── run_phase_a.py              # Phase A
│   ├── run_phase_b.py              # Phase B
│   ├── run_phase_c*.py             # Phase C
│   ├── run_e5_fraug_sweep.py       # E5 + E6
│   ├── run_e7_hamilton_sensitivity.py  # E7
│   ├── run_e8_robustness.py        # E8
│   ├── make_figures.py             # Figures
│   ├── extract_paper_numbers.py    # Trích số
│   └── results/                    # 42 CSV files
├── paper/
│   ├── draft_v2.md                 # Bản thảo (93KB)
│   ├── response_to_reviewers.md    # Response letter
│   └── figures/                    # 9 PNG figures
└── research/                       # Literature review
```

### 11.2 Thứ tự chạy

```bash
python phase_a/run_phase_a.py              # Phase A
python phase_a/run_phase_b.py              # Phase B
python phase_a/run_e5_fraug_sweep.py       # E5 + E6
python phase_a/run_e7_hamilton_sensitivity.py  # E7
python phase_a/run_e8_robustness.py        # E8
python phase_a/make_figures.py             # Figures
python phase_a/extract_paper_numbers.py    # Trích số
```

### 11.3 Dependencies

```
numpy, pandas, scipy, scikit-learn, xgboost, quantecon, statsmodels, arch
```

---

## 12. Bảng thuật ngữ đầy đủ

| Thuật ngữ | Tiếng Anh | Giải thích |
|-----------|-----------|-----------|
| **CPI** | Consumer Price Index | Chỉ số giá tiêu dùng — đo lường mức giá trung bình |
| **Lạm phát** | Inflation | CPI tăng theo thời gian |
| **Deflation** | Giảm phát | CPI giảm theo thời gian |
| **Data augmentation** | Tăng cường dữ liệu | Tạo thêm dữ liệu giả từ dữ liệu thật |
| **FFT** | Fast Fourier Transform | Biến đổi Fourier nhanh — chuyển thời gian → tần số |
| **IFFT** | Inverse FFT | Biến đổi Fourier ngược — tần số → thời gian |
| **Phổ tần số** | Frequency spectrum | Biểu đồ biên độ tại mỗi tần số |
| **Biên độ** | Amplitude | Độ lớn của sóng tại tần số k |
| **Pha** | Phase | Độ lệch của sóng (bắt đầu ở đâu) |
| **Cross-spectrum** | Cross-spectrum | Phổ tương quan chéo giữa hai biến |
| **Cross-correlation** | Cross-correlation | Tương quan giữa hai biến tại mỗi lag |
| **Hamilton filter** | Hamilton filter | Bộ lọc hồi quy tách trend/cycle |
| **Trend** | Xu hướng | Phần dài hạn, luôn tăng (CPI) |
| **Cycle** | Chu kỳ | Phần dao động quanh trend |
| **Business cycle** | Chu kỳ kinh doanh | Dao động kinh tế 18-96 tháng |
| **BC band** | Business-cycle band | Băng tần 18-96 tháng |
| **Noise band** | Noise band | Băng tần < 18 tháng |
| **Stationary** | Tính dừng | Mean và variance không đổi theo thời gian |
| **ADF test** | Augmented Dickey-Fuller | Kiểm định unit root |
| **KPSS test** | KPSS | Kiểm định stationarity |
| **OLS** | Ordinary Least Squares |Bình phương tối thiểu |
| **Log** | Logarithm | Lấy log tự nhiên — biến đổi nhân → cộng |
| **Dlog** | Δlog | Log-return = log(t) - log(t-1) ≈ % thay đổi |
| **Level** | Giá trị gốc | Giá trị nguyên gốc (không transform) |
| **Z-score** | Z-score | Chuẩn hóa: (x - mean) / std |
| **RMSE** | Root Mean Squared Error | Căn bậc hai trung bình bình phương sai số |
| **MAE** | Mean Absolute Error | Trung bình trị tuyệt đối sai số |
| **OOS** | Out-of-sample | Dữ liệu kiểm tra (không dùng train) |
| **Rolling origin** | Rolling origin | Đánh giá trên nhiều thời điểm liên tiếp |
| **DM test** | Diebold-Mariano | So sánh 2 mô hình dự báo |
| **CW test** | Clark-West | So sánh mô hình lồng nhau |
| **Holm adjustment** | Holm step-down | Hiệu chỉnh đa so sánh |
| **Bootstrap** | Bootstrap | Resampling để ước tính phân phối |
| **Permutation test** | Permutation test | Xáo trộn nhãn để kiểm tra significance |
| **p-value** | p-value | Xác suất thấy kết quả nếu H₀ đúng |
| **Confidence interval** | Khoảng tin cậy | Phạm vi chứa tham số thật với xác suất 95% |
| **Overfitting** | Học thuộc | Mô hình học noise thay vì signal |
| **Look-ahead bias** | Dùng thông tin tương lai | Sai lầm nghiêm trọng trong backtesting |
| **SBIC** | Stepwise BIC | Chọn biến theo tiêu chí Bayesian |
| **Feature** | Đặc trưng | Biến đầu vào cho mô hình ML |
| **Lag** | Lag | Giá trị quá khứ (lag1 = tháng trước) |
| **Synchronizer** | Đồng bộ hóa | Scenario augmentation bảo toàn cross-spectrum |
| **Chaos** | Hỗn loạn | Scenario augmentation phá hủy cấu trúc |
| **Time-Warper** | Co dãn thời gian | Scenario augmentation co dãn trục tần số |
| **FreqMask** | Che tần số | Đặt ngẫu nhiên bins tần số thành 0 |
| **FreqMix** | Trộn tần số | Thay thế bins bằng surrogate |
| **MBB** | Moving Block Bootstrap | Bootstrap khối di động |
| **Jittering** | Gaussian jittering | Thêm nhiễu Gaussian |
| **Surrogate data** | Dữ liệu thay thế | Dữ liệu giả có cùng tính chất thống kê |
| **FRED-MD** | FRED for Macro Diagnostics | Cơ sở dữ liệu kinh tế vĩ mô |
| **ARIMA** | AutoRegressive Integrated Moving Average | Mô hình dự báo truyền thống |
| **XGBoost** | Extreme Gradient Boosting | Mô hình gradient boosting mạnh |
| **Random Forest** | Rừng ngẫu nhiên | Ensemble 200 cây quyết định |
| **Linear Regression** | Hồi quy tuyến tính | Mô hình tuyến tính đơn giản |
| **Intensity** | Cường độ | Mức độ mạnh/yếu của augmentation |
| **Stream** | Luồng | Mỗi lần augmentation với seed khác nhau |
| **Convergence** | Hội tụ | Kết quả ổn định khi tăng samples |

---

## Ghi chú cuối

Tài liệu này dựa trên:
- Bản thảo `paper/draft_v2.md` (v2.1, 10.966 từ, 58 refs)
- Code `phase_a/pipeline_core.py` + 18 scripts thí nghiệm
- 42 file CSV kết quả trong `phase_a/results/`
- 9 figures trong `paper/figures/`

Dự án đã hoàn thành toàn bộ pipeline (10/10 stages) và đang ở giai đoạn **minor revision** cho journal submission. Việc còn lại cho tác giả: điền author/affiliation/CRediT/funding, chọn journal.
