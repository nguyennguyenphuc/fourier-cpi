# 📜 HỒ SƠ PHIÊN LÀM VIỆC TOÀN DIỆN — Dự án Fourier CPI
*Ngày: 06/06/2026 | Một phiên duy nhất: từ pipeline sơ bộ → bản nộp journal v2.1 + chương trình tối ưu Phase C*
*Mục đích file: tra cứu lại toàn bộ các bước, thực nghiệm, kết quả, subagents đã chạy.*

---

## 0. ĐẦU VÀO BAN ĐẦU (của người dùng)

| Tài liệu | Mô tả |
|---|---|
| `[03062026] Fourier_Augment_pipeline.txt` | Pipeline 7 bước sơ bộ (chưa hoàn thiện) |
| `Fourier_Hamilton.ipynb` (v1, giữ nguyên không sửa) | Code thực nghiệm Colab, "chưa cho kết quả tốt nhất" |
| `CPI_Features_data_Final.csv` | FRED-MD 13 biến, 579 dòng tháng (1/1978–3/2026) |

**Yêu cầu:** viết 1 bài nghiên cứu hoàn thiện về tăng cường dữ liệu CPI bằng Fourier. Pipeline sử dụng: **academic-pipeline (ARS) 10 stages**, mode full, target journal Q1/Q2 quốc tế, ngôn ngữ phiên tiếng Việt, bài báo tiếng Anh + abstract song ngữ.

**Quyết định của người dùng tại các checkpoint:**
1. Entry: Stage 1 (literature trước) → quay lại thực nghiệm
2. Chấp nhận thiết kế 2 trục ablation (modeling-space × augmentation) — từ câu hỏi của chính người dùng "có nên chạy trên dữ liệu trước khi tách trend?"
3. Phase A: làm toàn bộ A1–A9
4. Stage 4: revision đầy đủ P0+P1
5. Format: LaTeX+PDF + DOCX; Stage 6: tiếng Việt
6. Phase C: chạy toàn bộ C1–C6 + tải FRED-MD đầy đủ + cập nhật bài theo kết quả

---

## 1. DÒNG THỜI GIAN PIPELINE (10 stages + Phase A + Phase B + Phase C)

```
Intake → Stage 1 RESEARCH → [Phase A: thực nghiệm] → Stage 2 WRITE → Stage 2.5 INTEGRITY
→ Stage 3 REVIEW (5 reviewers) → Stage 4 REVISE [Phase B: thực nghiệm revision]
→ Stage 3' RE-REVIEW → Stage 4' (3 sửa nhỏ) → Stage 4.5 FINAL INTEGRITY → Stage 5 FINALIZE
→ Stage 6 PROCESS SUMMARY → [Phase C: chương trình tối ưu theo yêu cầu bổ sung]
```

### Stage 1 — RESEARCH (deep-research full mode)
- **Phase 1 SCOPING**: RQ Brief (FINER 21/25) + Methodology Blueprint + Devil's Advocate checkpoint 1 (PASS có điều kiện: bắt buộc rolling-origin; framing trung lập "khi nào augmentation giúp/hại").
- **Phase 2 INVESTIGATION — 5 subagents song song** (~55 nguồn verified, 0 fabrication):
  | Agent | Nhiệm vụ | Kết quả chính |
  |---|---|---|
  | Lit-search TS augmentation | RQ1: FrAug/RobustTAD/STAug/Dominant-Shuffle/surrogates | 12 nguồn; Dominant Shuffle dự đoán "full-spectrum hại" |
  | Lit-search Hamilton filter | RQ2: Hamilton 2018 + phê phán + 4 stationarity tests + Baxter-King | 12 nguồn; sửa lỗi Schüler là Bundesbank (không phải ECB) |
  | Lit-search CPI ML forecasting | RQ3: Medeiros/FRED-MD/DM-HLN/tree-extrapolation | 14 nguồn |
  | **Gap check adversarial** | RQ4: tấn công novelty claim | **Verdict (b): claim sống nhưng PHẢI THU HẸP** — CAROTS (ICML'25) chiếm dichotomy; FrAug chiếm FFT-aug-forecasting |
  | Lit-search augmentation kinh tế lượng | Bootstrap/spectral/synthetic | 12 nguồn; tìm ra **TFT-bootstrap (Kirch-Politis 2011)** làm trụ lý thuyết |
- **Phase 3 ANALYSIS**: Synthesis 5 themes + DA checkpoint 2 (phát hiện confound intensity-vs-structure → yêu cầu A7/A8).
- Files: `research/01_RQ_Brief_and_Methodology.md`, `02_Annotated_Bibliography.md`, `03_Synthesis_Gap_Analysis.md`.

### Phase A — Hoàn thiện thực nghiệm (trước khi viết)
**Subagent Explore audit notebook v1** phát hiện: thiếu Time-Warper; kết quả 3 kịch bản. Tự đọc code phát hiện thêm: `np.random.seed(42)` bị comment-out (audit ban đầu báo sai!).

**7 lỗi v1 đã sửa (bảng F1–F7, chi tiết: `research/05_PhaseA_Experiment_Report.md`):**
seed comment-out · thiếu Time-Warper · Theil U1 thay vì U2 · full-sample Hamilton filter (coefficient leakage) · trend extrapolation (RMSE nổ ~5.x trong 2021-22) · fixed-window 12 tháng (low power) · XGB underfit (lr=0.01).

**Code hạ tầng:** `phase_a/pipeline_core.py` (load/decompose, stationarity battery, CCF-PACF-SBIC lag selection, augment 3 kịch bản + flex variants, hamilton_realtime — khớp quantecon 1e-10, DM-HLN, Clark-West, cross-corr check) + runners `run_phase_a.py/_a2/_a3/_a4`.

**Thực nghiệm Phase A & kết quả chính** (CSV trong `phase_a/results/`):
| Khối | Thiết kế | Kết quả then chốt |
|---|---|---|
| P1 | Hamilton h=6,p=4 decompose | 13/13 biến dừng (consensus ≥3/4) |
| P2 | Fixed-window 12 tháng, multi-seed 10 | LR baseline 1.1445 khớp v1; multi-seed đảo kết luận 1-draw của v1 |
| P3/P3rt | Rolling-origin 60 origins (4/2021–3/2026), real-time Hamilton | Hamilton h=1 THUA naive (U2 1.37–1.65); trend extrapolation cũ cho 5.x ảo |
| P4 | Modeling-space ablation | **Δlog (0.81–0.89) ≫ Hamilton (1.99+) ≫ log-level (trees sụp đổ 2.8–3.7)**; benchmarks AO 0.8112, ARIMA(2,1,3) 0.7896 |
| P5rt | Sensitivity intensity×volume (Hamilton space) | Augmentation giúp nhất quán pipeline yếu (mild chaos LR p=.0026) |
| E1 | Δlog full-history + augmentation | Augmentation TRUNG TÍNH khi đủ dữ liệu (p=.34–.95) |
| E2 | h=6 filter-horizon-matched | Hamilton thắng naive6 (p<.0001) nhưng thua ARIMA6 (2.93) và Δlog-direct (3.55) |
| E3 | **Data-scarce 120 tháng, Δlog, mild/5copies** | Sync/mild/5x: LR p=.0025, RF p=.047, XGB p=.0055 — kết quả trung tâm (sau này phải qua seed-test ở Phase B) |
| P6c | Band-filtered cross-corr | sync .014 < warper .026 < chaos .206 — khớp Proposition 1 |
- Notebook tự chứa: `Fourier_Hamilton_v2.ipynb` (28 cells, chạy end-to-end 0 lỗi).
- Chứng minh giải tích: `research/04_Appendix_CrossSpectrum_Proof.md`.

### Stage 2 — WRITE
- `paper/draft_v1.md`: 8.139 từ, 49 refs, abstract EN+VI. Title v1: "...Causality-Preserving Fourier Data Augmentation...".
- In-pair evaluator: ACCEPT có ghi chú (multiplicity vá ngay; em-dash để vòng sau).

### Stage 2.5 — INTEGRITY (gate 1)
- **3 subagents verify 49 refs từ đầu** → 45 PASS, **4 lỗi bắt được**: Zhao "Dominant Shuffle" **bị REJECT khỏi ICLR 2025** (OpenReview) → đổi thành arXiv preprint; Zhang STAug sai DOI (→10097273); Kim thừa tiền tố "CAROTS:"; Moutonnet thiếu tác giả (chỉ 3: Moutonnet, Scott, Mandic).
- Script đối chiếu **62/62 số liệu** vs CSV (tự bắt thêm 1 lỗi: Bảng 2 RF 0.81→0.84 do nhầm run).
- 7-mode AI Research Failure Checklist: CLEAR → **PASS**.

### Stage 3 — REVIEW (5 subagents độc lập, IJF-class)
| Reviewer | Verdict | Phát hiện quan trọng nhất |
|---|---|---|
| EIC | Major | Title/abstract bán nhầm trọng tâm; cần multiplicity + external validity |
| R1 Methodology | Major (validity 5/10) | **Lỗi factual "11/12"** (E3 không có volume 3 → đúng là 9/9); nested DM cần Clark-West; cần window ladder |
| R2 Augmentation | Major | **CRITICAL: thiếu external baselines (MBB/FrAug/jitter)**; noise-shuffle confound; cần variance-matched chaos; n=1 seed |
| R3 Practitioner | Major | CRITICAL: headline "10 năm thắng 43 năm" là ràng buộc nhân tạo; 0 figures; chưa có ý nghĩa kinh tế |
| Devil's Advocate | 2 CRITICAL | **(C1) ordering dựa n=1 seed-stream; (C2) scarcity confound với regime-recency** |
- Editorial Decision: **MAJOR REVISION**; Roadmap P0/P1/P2 (38 concerns).

### Stage 4 — REVISE + Phase B (thực nghiệm revision)
Runner: `run_phase_b.py` (+ mở rộng `augment_flex`, MBB/jitter/FreqMask/FreqMix, Clark-West trong pipeline_core).
| Khối | Kết quả — ĐÂY LÀ BƯỚC NGOẶT |
|---|---|
| E4a seed-sweep 20 streams | **Ordering Sync<Warper<Chaos SỤP ĐỔ** (chỉ 4–6/20 streams; sync<chaos 10–11/20, binomial p≈.5). NHƯNG mọi kịch bản đều thắng baseline (CW p≤.0023; Holm: 4/9 cells <.05) |
| E4b window ladder 60→full | Gain giảm 7–13%→1–5%; baseline TĂNG theo cửa sổ → bác bỏ giải thích "recency" của DA |
| E4c external baselines | MBB/jitter KHÔNG giúp; sync thắng jitter (p=.001–.04); FreqMask/Mix một phần |
| **E4d mechanism arms** | 💥 **noiseonly ≈ sync (p=.80–.99); sync-no-noise ≈ null/HẠI** → toàn bộ gain từ **noise-band synchronized phase shuffle**, không phải BC-band! Variance-matched chaos ≈ sync |
| E4e DM vs benchmarks | Sync vs ARIMA: p=.23–.87 → "beats"→"**matches**" |
| E4f second target PPI | Không transfer (p=.43–.96) — scope condition |
| E4g Holm | sync-LR p_holm=.0095 sống sót |
- **Bài báo viết lại** → `draft_v2.md`: title mới "...Disentangling What Fourier-Domain Augmentation Must Preserve...", hypothesis gốc báo cáo là DISCONFIRMED, cơ chế noise-shuffle thành phát hiện trung tâm. 5 figures (`make_figures.py` → `paper/figures/fig1–5.png`). Response letter: `paper/response_to_reviewers.md` (38 concerns R→A→C).

### Stage 3' — RE-REVIEW (1 subagent verification)
- Verify từng concern tới raw CSV (kể cả tái tính từ per-stream data). **Verdict: MINOR** — 2 CRITICAL giải quyết thật; bắt thêm 1 typo (0.819→0.824) + chữ "monotonically" quá mạnh + yêu cầu nhúng Appendix A.

### Stage 4' + 4.5 — Sửa nhỏ + FINAL INTEGRITY
- 3 sửa cosmetic + Appendix A viết tiếng Anh nhúng vào bài. Integrity: 51 refs orphan-free; 17/17 số mới khớp; quét sạch claim cũ → **PASS zero issues**.

### Stage 5 — FINALIZE
- Cài pandoc + tectonic (brew). `paper_v2.tex` (XeLaTeX/TNR) → **`paper_v2.pdf`** (compile từ LaTeX, 1.5MB) + `paper_v2.docx` (5 hình nhúng).

### Stage 6 — PROCESS SUMMARY
- `paper/process_record.md` + `.pdf`: hành trình, đánh giá cộng tác 6 chiều (**84.7/100**), self-reflection với audit log 5 sai sót của AI đã bị bắt, bàn giao việc còn lại.

---

## 2. PHASE C — CHƯƠNG TRÌNH TỐI ƯU (theo yêu cầu "vì sao model không tốt hơn?")

**Plan**: `~/.claude/plans/indexed-hopping-papert.md`. Cổng thành công: thắng ARIMA DM p<.05 Holm-surviving. **KẾT QUẢ: KHÔNG ĐẠT cổng ở mọi cấu hình → kích hoạt nhánh null (đã được duyệt trước).**

### Deep research (5 subagents nền, kết quả: `research/07_PhaseC_DeepResearch.md`)
| Agent | Câu hỏi | Kết luận then chốt |
|---|---|---|
| DR1 | Medeiros 2021 thắng nhờ gì (đọc tận bảng)? | h=1 gain nhỏ nhất (0.844 vs RW; ~6% vs AR); RF **thua RW 2020–22**; 122 vars + 508 features; replication phải sửa 2 PCA-leakage bugs |
| DR2 | Combination puzzle | n=60: simple mean tối ưu; GR weights sẽ thua (đúng với C1) |
| DR3 | Ai thắng AO/ARIMA ở h=1? | **KHÔNG AI — parity là trần văn liệu**; edge duy nhất = nowcasting; UCSV bám regime tốt nhất |
| DR4 | Hybrid Zhang | Prior 0.25–0.35; gate Ljung-Box; Khashei-Bijari failure mode |
| DR5 | Noise augmentation theory | **TFT surrogates (Nakamura-Small-Hirata 2006) = tổ tiên chính danh**; IAAFT-vs-naive A/B = khoảng trống văn liệu; dose inverted-U; với trees frame là "on-manifold enrichment" (Bishop 1995 không áp dụng) |

### Thực nghiệm C1–C6 (runners `run_phase_c1/c2/c35/c4/c6.py`, kết quả `phase_a/results/C*.csv`, log: `research/08_PhaseC_Results_Log.md`)
| Khối | Thiết kế | Kết quả |
|---|---|---|
| C1 combination | EW/InvMSE/GR pools {ML, ARIMA, AO} + per-stream 20 | Best EW 3-leg **0.7653** (−3.1% vs ARIMA) p=.37; per-stream 9/20 thắng → underpowered |
| C2 hybrid | ML trên residual ARIMA (dạng Khashei-Bijari), ±sync, 2 windows | Ljung-Box mở (p=.0015) NHƯNG OOS R² ÂM mọi cell → **KILLED**; sync giảm thiệt hại |
| C35 = C3×C5 | FRED-MD **116 biến** (tải vintage 9/2025), PCA-8 real-time, direct h=3/6/12, sync 8 streams, Ridge-484, benchmarks 4 loại | Combination thắng ARIMA SỐ HỌC cả 3 h (h=6: 2.955 vs 3.034) đều ns; **augmentation significant lần 3** (CW p=.017/.051/.039); **Ridge-484 thất bại** (tái lập Naghi-regime) |
| C4 noise-band | Cutoff {12,18,24,36} × frac {.3,.6,1} + **IAAFT-synchronized** + dose {2,5,10} | Mọi arm thắng baseline (p<.05); best cut36/10copies XGB **0.7860** (dưới ARIMA số học, ns); **IAAFT ≈ naive** (A/B đầu tiên); full > partial; dose đơn điệu |
| C6 tuning | Grid 18 configs validate pre-OOS | Tuned 0.7950 vs default 0.7979 → NULL |

### Cập nhật bản thảo → v2.1 (nhánh null)
- Thêm §5.8 "Can the parity ceiling be broken? A systematic attempt" + TFT/Bishop/Dhifallah-Lu vào §5.7 + cập nhật Limitations.
- +7 refs verified (Bishop 1995; Dhifallah-Lu 2021; Faust-Wright 2013; Khashei-Bijari 2011; Nakamura et al. 2006; Stock-Watson 2004; Zhang 2003) → **58 refs**.
- Integrity: orphans NONE; 7/7 số mới khớp CSV. PDF/DOCX recompiled. **10.966 từ.**

---

## 3. BẢNG SỐ LIỆU CHUẨN (để trích nhanh — mọi số trace về CSV)

**Benchmarks h=1 (rolling 60 origins, 4/2021–3/2026, thang CPI gốc):** Naive RW 1.3632 · AO 0.8112 · ARIMA(2,1,3) 0.7896

**Δlog space h=1:** baseline full-history LR/RF/XGB = 0.807/0.812/0.881 · scarce-120 baseline = 0.871/0.898/0.878 · scarce-120 + sync/mild/5x (seed-avg 20 streams) = 0.828/0.796/0.794 (CW p≤.0023) · noiseonly = 0.828/0.794/0.795 · sync-no-noise = 0.871/0.968/0.943 (null/hại)

**Tốt nhất từng đạt:** pool EW{syncXGB,ARIMA,AO} 0.7653 (p=.37) · C4 cut36/10copies XGB 0.7860 · multi-horizon EW h=6 2.955 vs ARIMA 3.034 (p=.68)

**Leakage demo:** fixed-window full-sample 1.14 ảo → rolling+extrapolation 5.75 vỡ → real-time 1.99 thật.

---

## 4. DANH MỤC TOÀN BỘ SUBAGENTS ĐÃ CHẠY (24)

| # | Lúc nào | Loại | Nhiệm vụ |
|---|---|---|---|
| 1 | Intake | Explore | Audit notebook v1 (lưu ý: báo nhầm seed "SAFE") |
| 2–6 | Stage 1 | 5× general-purpose | Lit search 4 nhánh + adversarial gap check |
| 7–9 | Stage 2.5 | 3× general-purpose | Verify refs A–G / H–P / Q–Z (bắt 4 lỗi) |
| 10–14 | Stage 3 | 5× general-purpose | EIC + R1 + R2 + R3 + Devil's Advocate |
| 15 | Stage 3' | general-purpose | Verification re-review (tới raw CSV) |
| 16 | Phase C plan | Plan | Thiết kế chương trình C1–C6 + kill criteria |
| 17–21 | Phase C | 5× general-purpose (nền) | DR1–DR5 |
| 22–24 | (3 agents Stage 2.5 lần đầu bị API error — chạy lại = #7–9) | | |

## 5. SAI SÓT CỦA AI BỊ BẮT TRONG PHIÊN (audit log đầy đủ: `paper/process_record.md`)

1. Audit đầu báo seed "SAFE" trong khi bị comment-out → tự bắt khi đọc code gốc.
2. Trình bày ordering E3 đơn-seed như "kết quả vàng" → DA + seed-sweep bác bỏ.
3. Stage 1 verify lọt Zhao-ICLR-reject + Zhang-DOI-sai → Stage 2.5 bắt.
4. 3 lỗi số transcription ("11/12"; Bảng 2 RF; 0.819) → tự kiểm + R1 + re-review bắt.
5. Thiết kế rolling đầu dùng trend extrapolation → tự bắt, chuyển hóa thành đóng góp §5.2.

## 6. SƠ ĐỒ FILE (artifact inventory)

```
Fourier CPI/
├── SESSION_RECORD.md                ← file này
├── CPI_Features_data_Final.csv      (input gốc)
├── [03062026] Fourier_Augment_pipeline.txt (input gốc)
├── Fourier_Hamilton.ipynb           (v1 gốc — KHÔNG sửa)
├── Fourier_Hamilton_v2.ipynb        (notebook tự chứa, đã chạy 0 lỗi)
├── data/fredmd_full.csv             (FRED-MD 126 biến, vintage 9/2025)
├── research/
│   ├── 01_RQ_Brief_and_Methodology.md
│   ├── 02_Annotated_Bibliography.md       (~55 nguồn verified + danh sách loại)
│   ├── 03_Synthesis_Gap_Analysis.md
│   ├── 04_Appendix_CrossSpectrum_Proof.md (bản tiếng Việt; bản EN đã nhúng vào paper)
│   ├── 05_PhaseA_Experiment_Report.md     (7 lỗi v1, thiết kế, kết quả)
│   ├── 07_PhaseC_DeepResearch.md          (DR1–DR5)
│   └── 08_PhaseC_Results_Log.md           (C1–C6 + kết luận)
├── phase_a/
│   ├── pipeline_core.py             (module lõi tái sử dụng)
│   ├── run_phase_a.py /_a2 /_a3 /_a4    (P1–P6, realtime, E1–E2, E3)
│   ├── run_phase_b.py               (E4a–E4g revision experiments)
│   ├── run_phase_c1/c2/c35/c4/c6.py (Phase C)
│   ├── build_notebook_v2.py, make_figures.py, p6c_band_check.py
│   └── results/                     (~40 file CSV/JSON — nguồn sự thật mọi con số)
└── paper/
    ├── draft_v1.md                  (lịch sử)
    ├── draft_v2.md                  (v2.1 hiện hành — 10.966 từ, 58 refs)
    ├── paper_submission.md          (nhúng hình)
    ├── paper_v2.tex / .pdf / .docx  (bản nộp)
    ├── figures/fig1–5.png
    ├── response_to_reviewers.md     (38 concerns R→A→C)
    └── process_record.md / .pdf     (Stage 6)
```

## 7. TRẠNG THÁI CUỐI & VIỆC CÒN LẠI

**Câu chuyện bài báo (v2.1):** augmentation phổ giúp đáng kể khi khan hiếm dữ liệu (3 lần xác nhận độc lập, Holm/CW-surviving, thắng MBB/jittering); thành phần hoạt động = noise-band synchronized phase shuffle (hypothesis causality-ordering bị disconfirm trung thực); parity với ARIMA là trần (văn liệu + 6 hướng tối ưu thất bại có hệ thống); 2 cảnh báo phương pháp (leakage 2×, filter-horizon matching).

**Việc còn lại cho tác giả:**
1. Điền tên tác giả / affiliation / CRediT / funding (placeholder trong Declarations).
2. Đọc duyệt `paper_v2.pdf` toàn văn (trách nhiệm khoa học cuối thuộc con người).
3. Chọn journal (EIC mô phỏng gợi ý hạng *International Journal of Forecasting*) → chỉnh format theo guide.
4. Tùy chọn nếu reviewer thật yêu cầu: UC-SV benchmark; block-bootstrap DM; emerging-market CPI.
5. Hướng bài báo thứ 2 (nếu muốn "beats" thật): OOS pre-2020 / emerging-market CPI / nowcasting features (giá xăng daily, components) — theo DR3 đây là nguồn edge h=1 duy nhất văn liệu công nhận.

**Cách tái lập bất kỳ kết quả nào:** mọi runner trong `phase_a/` chạy độc lập (`python3 run_phase_*.py`), seed cố định (MASTER_SEED=42, origin/stream-dependent), môi trường: Python 3.11, quantecon 0.11.2, arch 8.0, scikit-learn, xgboost, statsmodels, scipy; pandoc + tectonic cho bản phẩm.
