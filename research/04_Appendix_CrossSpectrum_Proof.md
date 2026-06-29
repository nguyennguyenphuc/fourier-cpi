# Phụ lục A — Chứng minh: Synchronizer bảo toàn cấu trúc tương quan chéo

*Yêu cầu A9 (Devil's Advocate Checkpoint 1, mục 5): claim "bảo toàn 100% cross-correlation" phải được chứng minh, không khẳng định suông.*

## Mệnh đề

Cho hai chuỗi dừng $x_t, y_t$ ($t = 0, \dots, N-1$) với biến đổi Fourier rời rạc $X_k, Y_k$. Xét phép biến đổi **Synchronizer** trên một dải tần $\mathcal{B}$:

$$\tilde{X}_k = \alpha\, X_k e^{i\Delta\theta}, \quad \tilde{Y}_k = \alpha\, Y_k e^{i\Delta\theta}, \quad k \in \mathcal{B}$$

với **cùng một** vô hướng $\alpha > 0$ và **cùng một** góc dịch pha $\Delta\theta$ áp dụng cho mọi biến (kèm điều kiện liên hợp Hermitian $\tilde{X}_{N-k} = \overline{\tilde{X}_k}$ để chuỗi sau IFFT là số thực).

**Khi đó:** hàm tương quan chéo chuẩn hóa (normalized cross-correlation function) giữa hai thành phần thuộc dải $\mathcal{B}$ được bảo toàn nguyên vẹn tại mọi độ trễ $\tau$.

## Chứng minh

**Bước 1 — Cross-spectrum.** Cross-spectrum (circular) của hai chuỗi tại tần số $k$ là $S_{xy}(k) = X_k \overline{Y_k}$. Theo định lý Wiener–Khinchin (dạng cross), hàm tương quan chéo circular là IDFT của cross-spectrum:

$$R_{xy}(\tau) = \frac{1}{N}\sum_{k} X_k \overline{Y_k}\, e^{i 2\pi k \tau / N}.$$

**Bước 2 — Tác động của Synchronizer lên cross-spectrum.** Với $k \in \mathcal{B}$:

$$\tilde{S}_{xy}(k) = \tilde{X}_k \overline{\tilde{Y}_k} = \left(\alpha X_k e^{i\Delta\theta}\right)\overline{\left(\alpha Y_k e^{i\Delta\theta}\right)} = \alpha^2 X_k \overline{Y_k}\, e^{i\Delta\theta} e^{-i\Delta\theta} = \alpha^2 S_{xy}(k).$$

**Góc pha tương đối giữa hai biến triệt tiêu hoàn toàn** — cross-spectrum chỉ bị scale bởi hằng số dương $\alpha^2$, không đổi pha. Vì coherence và phase-lead/lag giữa các cặp biến được mã hóa trong *pha* của cross-spectrum, quan hệ lead–lag (nhân quả Granger ở miền tần số) **không suy suyển**.

**Bước 3 — Chuẩn hóa.** Auto-spectra cũng bị scale đúng $\alpha^2$: $\tilde{S}_{xx}(k) = \alpha^2 S_{xx}(k)$, $\tilde{S}_{yy}(k) = \alpha^2 S_{yy}(k)$. Do đó tương quan chéo chuẩn hóa (và coherence):

$$\tilde{\rho}_{xy}(\tau)\big|_{\mathcal{B}} = \frac{\alpha^2 R_{xy}(\tau)}{\sqrt{\alpha^2 R_{xx}(0)}\sqrt{\alpha^2 R_{yy}(0)}}\Bigg|_{\mathcal{B}} = \rho_{xy}(\tau)\big|_{\mathcal{B}}. \qquad \blacksquare$$

## Diễn giải kinh tế lượng

1. **Scalar amplitude $\alpha$**: phóng to/thu nhỏ đồng loạt biên độ chu kỳ kinh doanh của *tất cả* các biến — tương đương một nền kinh tế có cú sốc chu kỳ mạnh/yếu hơn nhưng cơ chế truyền dẫn (transmission mechanism) giữ nguyên.
2. **Scalar phase $\Delta\theta$**: trong miền thời gian, dịch pha đồng nhất xấp xỉ một phép tịnh tiến thời gian *chung* cho thành phần dải $\mathcal{B}$ của mọi biến — mọi sự kiện kinh tế trượt đi cùng một khoảng, nên khoảng cách lead–lag *giữa* các biến (ví dụ: OILPRICE dẫn trước CPI 1–2 tháng) không đổi.
3. **Đối chiếu — Chaos**: với $\alpha_k, \Delta\theta_{k}$ ngẫu nhiên *theo từng tần số* và *độc lập giữa các biến*, cross-spectrum trở thành $\alpha_k^{(x)}\alpha_k^{(y)} S_{xy}(k) e^{i(\Delta\theta_k^{(x)} - \Delta\theta_k^{(y)})}$ — pha tương đối bị nhiễu loạn ngẫu nhiên → quan hệ lead–lag bị phá hủy. Đây chính là trục "causality-breaking".
4. **Time-Warper** nằm giữa: co giãn trục tần số bằng *cùng một* $\beta$ cho mọi biến giữ nguyên *tỷ lệ* lead–lag (mọi khoảng cách thời gian co giãn đồng nhất) nhưng thay đổi *giá trị tuyệt đối* của chúng.

## Lưu ý phạm vi (trung thực học thuật)

- Đẳng thức trên là **chính xác cho thành phần thuộc dải $\mathcal{B}$** và cho tương quan *circular*. Tương quan tuyến tính (non-circular) sai khác một lượng biên $O(1/N)$ do hiệu ứng wrap-around của DFT — không đáng kể với $N \approx 500$.
- Toàn chuỗi tái hợp (BC band đã augment + noise band đã shuffle + tần số thấp giữ nguyên) chỉ bảo toàn *xấp xỉ* tương quan chéo tổng thể; mức sai lệch thực nghiệm được báo cáo trong kiểm tra số học P6 (file `phase_a/results/P6_crosscorr_preservation.csv`) — kỳ vọng: Sync ≪ Warper < Chaos.
- Phát biểu trong bài báo nên là: *"preserves the cross-correlation structure of the business-cycle band exactly, and the total cross-correlation approximately"* — KHÔNG dùng "100%" cho toàn chuỗi.
