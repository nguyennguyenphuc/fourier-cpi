# Hồ sơ Quá trình Tạo lập Bài báo (Paper Creation Process Record)

*Dự án: "When Does Spectral Augmentation Help? Disentangling What Fourier-Domain Augmentation Must Preserve for Machine-Learning CPI Forecasting"*
*Pipeline: academic-pipeline v3.11.1 (ARS) | Ngày hoàn thành: 06/06/2026 | Ngôn ngữ phiên: tiếng Việt*

---

## 1. Hành trình tạo lập

| Giai đoạn | Nội dung | Kết quả then chốt |
|---|---|---|
| **Intake** | Người dùng cung cấp: pipeline 7 bước sơ bộ, notebook v1 chưa cho kết quả tốt, dataset FRED-MD 13 biến | Chẩn đoán: thực nghiệm chưa đủ điều kiện viết bài; lộ trình Stage 1 → Phase A → Stage 2+ |
| **Stage 1 — RESEARCH** | 5 nhánh tìm kiếm song song, ~55 nguồn verified; adversarial novelty check | Novelty claim bị **thu hẹp** (CAROTS, FrAug đã chiếm 2 mảnh); framing trung lập "khi nào giúp/hại" được khóa từ đầu |
| **Can thiệp của người dùng** | Câu hỏi "có nên chạy lại trên dữ liệu trước khi tách trend?" | → Trở thành **trục modeling-space ablation** — một trong các đóng góp chính của bài |
| **Phase A — Thực nghiệm** | Sửa 7 lỗi của v1 (seed comment-out, thiếu Time-Warper, Theil U1, full-sample filter leakage, trend extrapolation, fixed-window, XGB underfit); chạy P1–P6 + E1–E3 | Phát hiện real-time Hamilton + filter-horizon matching; kết quả E3 "vàng" (sau này bị điều chỉnh) |
| **Stage 2 — WRITE** | Bản thảo v1 8.139 từ, 49 refs, abstract song ngữ | Tự bắt 1 lỗi transcription (Bảng 2) khi tự kiểm |
| **Stage 2.5 — INTEGRITY** | Verify độc lập 49 refs + 62 số liệu | Bắt 4 lỗi lọt lưới Stage 1: **Zhao bị reject ICLR** (nghiêm trọng), Zhang sai DOI, Kim sai title, Moutonnet thiếu tác giả |
| **Stage 3 — REVIEW** | 5 reviewers độc lập: 4× Major + DA 2 CRITICAL | DA: "ordering n=1 seed"; R2: "noise-shuffle confound" — cả hai sau này được chứng minh là ĐÚNG |
| **Stage 4 — REVISE (Phase B)** | 7 khối thực nghiệm mới (E4a–g): 20-seed sweep, window ladder, 4 external baselines, 3 mechanism arms, Holm/Clark-West, second target | **Hypothesis trung tâm bị disconfirm**; cơ chế thật = noise-band synchronized shuffle; claim "beats ARIMA" hạ thành "matches" |
| **Stage 3' — RE-REVIEW** | Verification từng concern tới raw CSV | **Minor Revision** — 2 CRITICAL xác nhận giải quyết; bắt thêm 1 typo (0.819→0.824) |
| **Stage 4' + 4.5** | 3 sửa cosmetic + final integrity (51 refs, 17 số mới, quét claim cũ) | **PASS — zero issues** |
| **Stage 5 — FINALIZE** | MD → LaTeX → PDF (tectonic) + DOCX (Pandoc) + 5 figures 300dpi | Bộ bản phẩm nộp hoàn chỉnh |

**Bước ngoặt của dự án:** kết quả Phase B không bảo vệ luận đề ban đầu mà lật đổ nó — và bài báo trở nên *mạnh hơn* nhờ điều đó. Thứ tự causality-preservation (điểm bán hàng của v1) tan rã dưới 20 seed-streams; phép xáo trộn pha dải nhiễu — chi tiết "đồng nhất hóa" mà mọi kịch bản dùng chung — hóa ra là thành phần hoạt động duy nhất. Phiên bản cuối báo cáo trung thực cả phát hiện dương tính (augmentation giúp khi khan hiếm dữ liệu, sống sót Holm + Clark-West, thắng MBB/jittering) lẫn phủ định (hypothesis gốc sai, không transfer sang PPI, chỉ ngang ARIMA).

## 2. Đánh giá chất lượng cộng tác (6 chiều, 1–100)

*Nguyên tắc: trung thực, có bằng chứng, không thổi phồng.*

| # | Chiều | Điểm | Bằng chứng |
|---|---|---|---|
| 1 | Định hướng & quyết định của người dùng | **82** | Các quyết định cấu trúc đều do người dùng chốt tại checkpoint (entry point, panel review, phạm vi revision, formats); một can thiệp phương pháp luận có giá trị cao (modeling-space). Trừ điểm: phần lớn checkpoint được xác nhận nhanh ("tiếp tục") — mức độ thẩm định nội dung chi tiết của người dùng không quan sát được |
| 2 | Phân công người–AI | **85** | AI đảm nhận thực thi (code, search, viết, verify); người dùng giữ quyền phê duyệt tại mọi cổng bắt buộc. Phân công rõ, không lẫn vai |
| 3 | Cơ chế phản biện & kiểm soát chất lượng | **90** | 3 tầng độc lập (integrity ×2, review 5 người, re-review verify tới raw data) hoạt động thật: mỗi tầng đều bắt được lỗi mà tầng trước bỏ sót (4 lỗi refs; ordering artifact; 3 lỗi số liệu) |
| 4 | Trung thực học thuật | **93** | Hypothesis bị disconfirm được đưa lên headline; mọi claim rút lại đều quét sạch; forking-paths được disclose trong chính bài báo; 0 fabrication qua 2 vòng verify |
| 5 | Hiệu quả quy trình | **78** | Một phiên hoàn thành từ ý tưởng → bản nộp. Trừ điểm: 2 lượt chạy rolling-origin bị bỏ (thiết kế trend sai → phải làm lại); một số kết quả trung gian (E3 đơn-seed) được trình bày như kết luận trước khi replication — gây một vòng sửa lớn lẽ ra tránh được nếu seed-sweep chạy từ đầu |
| 6 | Giá trị đầu ra | **80** | Bản thảo Q1/Q2-ready với 3 đóng góp đứng vững (mechanism identification; evaluation-design pitfalls; conditional augmentation evidence) + mã tái lập đầy đủ. Trừ điểm: claim cuối khiêm tốn hơn kỳ vọng ban đầu; external validity còn 1 target null |

**Trung bình: 84.7/100.** Phân loại quan sát cộng tác (advisory, không chặn): mô hình *ủy quyền cao – giám sát tại điểm quyết định*; can thiệp nội dung của người dùng ít nhưng đúng chỗ (câu hỏi modeling-space là can thiệp giá trị nhất phiên).

## 3. Báo cáo tự phản tư của AI (AI Self-Reflection)

**Những gì hoạt động tốt:**
- Khóa framing trung lập từ Devil's Advocate Checkpoint 1 — nhờ đó khi hypothesis sụp đổ, bài báo không cần "xoay trục" mà chỉ cần báo cáo.
- Quy tắc "mọi số trace về CSV" + seed tường minh khiến việc verify của reviewer/re-reviewer khả thi và nhanh.
- Cử agent adversarial tấn công novelty claim ngay từ Stage 1 đã tránh được việc xây bài quanh một claim không giữ nổi.

**Sai sót đã mắc (audit log):**

| # | Sai sót | Tầng bắt được | Bài học |
|---|---|---|---|
| 1 | Audit notebook ban đầu báo seed "SAFE" trong khi `np.random.seed(42)` bị comment-out | Tự phát hiện khi đọc code gốc trực tiếp | Không tin tóm tắt của agent khảo sát cho chi tiết quyết định reproducibility |
| 2 | Trình bày ordering E3 đơn-seed như phát hiện trung tâm ("kết quả vàng") | Stage 3 (DA-C1) + Phase B | Không công bố thứ tự/ranking từ một draw; replication trước, kết luận sau |
| 3 | Stage 1 verify lọt: Zhao "ICLR 2025" (thực tế bị reject), Zhang sai DOI | Stage 2.5 (verify độc lập vòng 2) | Venue claim của preprint phải check OpenReview decision, không suy ra từ trích dẫn của người khác |
| 4 | 3 lỗi số liệu transcription ("11/12"; Bảng 2 RF; 0.819) | Tự kiểm + R1-W3 + Re-review | Mọi con số trong văn bản phải sinh từ script đối chiếu, không gõ tay |
| 5 | Thiết kế rolling-origin đầu tiên dùng trend extrapolation → RMSE ảo 5.x | Tự phát hiện qua chẩn đoán P4 | Sự cố này được chuyển hóa thành đóng góp §5.2 của bài — nhưng lẽ ra phải thiết kế real-time từ đầu |

**Failure-mode checklist (7 modes) — kết quả 2 vòng (Stage 2.5 + 4.5):** cả 7 modes CLEAR ở vòng cuối; chi tiết trong báo cáo Stage 4.5. Đáng chú ý: mode 7 (frame-lock) có bằng chứng âm tính mạnh — pipeline đã đảo kết luận trung tâm khi dữ liệu yêu cầu.

**Giới hạn của hồ sơ này:** do AI tự soạn; các điểm số mục 2 là tự đánh giá có bằng chứng nhưng không thay thế thẩm định độc lập của con người. Người dùng chịu trách nhiệm cuối cùng về nội dung bài báo trước khi nộp (đã ghi trong AI-usage disclosure của bản thảo).

## 4. Việc còn lại trước khi nộp (bàn giao cho tác giả)

1. Điền tên tác giả, affiliation, CRediT, funding (placeholder trong Declarations).
2. Chọn journal đích cụ thể (gợi ý từ EIC mô phỏng: *International Journal of Forecasting* hoặc tương đương) → chỉnh format theo guide của journal.
3. Cân nhắc 2 residual tùy chọn: UC-SV benchmark; emerging-market CPI (fix triệt để R3-W1).
4. Đọc lại toàn văn `paper_v2.pdf` — đặc biệt Abstract và §5.6–5.8 — với tư cách người chịu trách nhiệm khoa học.
