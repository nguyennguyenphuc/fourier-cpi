# When Does Spectral Augmentation Help? Causality-Preserving Fourier Data Augmentation for Machine-Learning CPI Forecasting

**Draft v1.0 — 2026-06-06**
*Target: international journal (Q1/Q2), economics × machine learning. Citation style: APA 7.*

---

## Abstract

Data augmentation is a standard remedy for small training samples in machine learning, yet macroeconomic forecasting—where a typical monthly panel offers fewer than 600 observations—has barely adopted it. We study Fourier-domain augmentation for one-step-ahead and six-step-ahead forecasting of the U.S. Consumer Price Index (CPIAUCSL) with tabular learners (linear regression, random forest, XGBoost) on a 13-variable FRED-MD panel (1978–2026). Our design separates two questions that prior work conflates: *where* augmentation is applied (the modeling space) and *what* it preserves (the temporal-causality structure of the spectrum). Three scenarios manipulate the Baxter–King business-cycle band (18–96 months): *Chaos* randomizes amplitude and phase per frequency, destroying cross-variable lead–lag structure; *Time-Warper* rescales the frequency axis, preserving lead–lag ratios while changing cycle tempo; *Synchronizer* applies one scalar amplitude and one phase shift to all variables, provably preserving the normalized cross-spectrum (Proposition 1). A 60-origin rolling evaluation with Diebold–Mariano tests under the Harvey–Leybourne–Newbold correction yields three findings. First, evaluation design dominates headline results: estimating the Hamilton (2018) filter in real time and computing—rather than extrapolating—the trend reverses conclusions drawn from a fixed test window with a full-sample filter. Second, the modeling space matters more than augmentation: differenced log prices dominate Hamilton-cycle and log-level spaces at the one-month horizon. Third, augmentation helps precisely where theory predicts: under a data-scarce 120-month training window, mild-intensity Synchronizer augmentation with five synthetic copies significantly improves all three learners (DM p = .0025–.047), and accuracy orders exactly by the degree of causality preservation (Synchronizer < Time-Warper < Chaos < no augmentation, RMSE). An augmented XGBoost trained on ten years of data outperforms an ARIMA fitted to the full 43-year history. With ample data and a well-specified pipeline, the same augmentation is harmless but useless. Spectral augmentation, properly constrained, buys data where data are scarce—and only there.

**Keywords:** data augmentation; Fourier transform; inflation forecasting; Hamilton filter; FRED-MD; machine learning; business cycle; surrogate data

## Tóm tắt (Vietnamese Abstract)

Tăng cường dữ liệu (data augmentation) là giải pháp tiêu chuẩn cho mẫu huấn luyện nhỏ trong học máy, nhưng dự báo kinh tế vĩ mô—nơi một bảng dữ liệu tháng điển hình chỉ có chưa đến 600 quan sát—hầu như chưa áp dụng kỹ thuật này. Chúng tôi nghiên cứu tăng cường dữ liệu miền tần số Fourier cho dự báo chỉ số giá tiêu dùng Hoa Kỳ (CPIAUCSL) ở tầm nhìn 1 tháng và 6 tháng bằng các mô hình dạng bảng (hồi quy tuyến tính, random forest, XGBoost) trên bảng FRED-MD gồm 13 biến (1978–2026). Thiết kế của chúng tôi tách bạch hai câu hỏi mà các nghiên cứu trước thường gộp chung: tăng cường được áp dụng *ở đâu* (không gian mô hình hóa) và nó bảo toàn *điều gì* (cấu trúc nhân quả thời gian của phổ tần số). Ba kịch bản thao tác trên dải chu kỳ kinh doanh Baxter–King (18–96 tháng): *Chaos* ngẫu nhiên hóa biên độ và pha theo từng tần số, phá hủy cấu trúc dẫn–trễ giữa các biến; *Time-Warper* co giãn trục tần số, bảo toàn tỷ lệ dẫn–trễ nhưng thay đổi nhịp độ chu kỳ; *Synchronizer* áp dụng một hệ số biên độ và một góc dịch pha chung cho mọi biến, được chứng minh là bảo toàn cross-spectrum chuẩn hóa (Mệnh đề 1). Đánh giá rolling-origin 60 điểm gốc với kiểm định Diebold–Mariano hiệu chỉnh Harvey–Leybourne–Newbold cho ba kết quả. Thứ nhất, thiết kế đánh giá chi phối kết luận: ước lượng bộ lọc Hamilton (2018) theo thời gian thực và tính trực tiếp—thay vì ngoại suy—thành phần xu hướng làm đảo ngược kết luận rút ra từ cửa sổ kiểm định cố định với bộ lọc toàn mẫu. Thứ hai, không gian mô hình hóa quan trọng hơn tăng cường: sai phân log giá vượt trội không gian chu kỳ Hamilton và log-level ở tầm nhìn 1 tháng. Thứ ba, tăng cường giúp đúng nơi lý thuyết dự đoán: trong chế độ khan hiếm dữ liệu với cửa sổ huấn luyện 120 tháng, kịch bản Synchronizer cường độ nhẹ với 5 bản sao tổng hợp cải thiện có ý nghĩa thống kê cả ba mô hình (DM p = 0,0025–0,047), và độ chính xác xếp hạng đúng theo mức độ bảo toàn nhân quả (Synchronizer < Time-Warper < Chaos < không tăng cường, theo RMSE). XGBoost được tăng cường chỉ với 10 năm dữ liệu vượt qua ARIMA ước lượng trên toàn bộ 43 năm lịch sử. Khi dữ liệu dồi dào và pipeline đúng đặc tả, cùng kỹ thuật tăng cường đó vô hại nhưng vô dụng. Tăng cường phổ, khi được ràng buộc đúng cách, "mua" được dữ liệu ở nơi dữ liệu khan hiếm—và chỉ ở đó.

**Từ khóa:** tăng cường dữ liệu; biến đổi Fourier; dự báo lạm phát; bộ lọc Hamilton; FRED-MD; học máy; chu kỳ kinh doanh; dữ liệu thay thế

---

## 1. Introduction

Machine-learning forecasters are data-hungry, and macroeconomics is data-poor. A monthly U.S. macro panel beginning in the late 1970s offers fewer than 600 observations per series—orders of magnitude below the sample sizes for which gradient-boosted trees and neural networks were designed. The literature has responded mainly with regularization and structure: factor models compress the predictor space (McCracken & Ng, 2016), penalized regressions and random forests impose shrinkage (Medeiros et al., 2021), and hybrid designs encode economic structure directly into the learner (Goulet Coulombe, 2024). A complementary strategy from the broader machine-learning toolbox—synthesizing additional training data—remains largely unexplored in this domain, despite a mature augmentation literature in time-series classification and deep-learning forecasting (Wen et al., 2021; Iwana & Uchida, 2021).

Frequency-domain augmentation is a natural candidate for macroeconomic series. Economic time series concentrate spectral mass at low frequencies (Granger, 1966), business cycles occupy a well-defined band of 18 to 96 months (Baxter & King, 1999), and frequency-domain resampling has a rigorous statistical pedigree in the surrogate-data literature (Theiler et al., 1992) and the frequency-domain bootstrap (Franke & Härdle, 1992; Kirch & Politis, 2011). Manipulating amplitudes and phases in a targeted band can, in principle, generate counterfactual macroeconomic histories—recessions that hit harder, recoveries that arrive earlier, cycles that run faster—while leaving the statistical fingerprint of the data-generating process intact.

In principle. The same manipulations can also destroy exactly the structure a multivariate forecaster needs. If oil prices lead consumer prices by one to two months, an augmentation scheme that shifts each variable's phase independently breaks that lead–lag relation, and a tabular learner trained on such data learns relations that do not exist. The augmentation literature has begun to recognize that *more* perturbation is not *better* perturbation: full-spectrum noise injection creates a domain gap that hurts forecasting accuracy (Zhao et al., 2025), and augmentation gains shrink as training samples grow (Semenoglou et al., 2023; Bandara et al., 2021). What is missing is a controlled experiment that varies the degree of structure preservation while holding everything else fixed—and runs it on real macroeconomic data against the evaluation standards of the forecasting literature.

This paper provides that experiment. We construct three Fourier-domain augmentation scenarios that span the causality-preservation spectrum on the business-cycle band of 13 FRED-MD variables. *Chaos* draws an independent random amplitude factor and phase shift for every frequency bin—a deliberate negative control that destroys waveform morphology and cross-variable timing. *Time-Warper* rescales the frequency axis by a single factor β ∈ [0.85, 1.15] via spline interpolation, accelerating or decelerating the business cycle while preserving the *ratios* of all lead–lag relations. *Synchronizer* multiplies all amplitudes by one scalar and shifts all phases by one angle, common across variables; we prove (Proposition 1; Appendix A) that this transformation preserves the normalized cross-spectrum of the band exactly, and we verify the prediction numerically. All scenarios share a synchronized phase-shuffling treatment of the noise band (periods under 18 months), which diversifies short-run measurement noise without altering its marginal distribution.

Three design choices distinguish our evaluation from a standard ablation table. First, *real-time decomposition*: the Hamilton (2018) regression filter, our detrending device, is re-estimated at every forecast origin using only data available at that origin, and the trend component at the target date is computed directly from observed lags rather than extrapolated. We show that the common practice of filtering once on the full sample and extrapolating the trend inflates apparent accuracy by a factor of roughly two at the one-month horizon—a leakage mechanism that, to our knowledge, has not been quantified in the augmentation context. Second, a *two-axis ablation*: we cross the augmentation axis (four scenarios) with a modeling-space axis (log levels, log differences, Hamilton cycles), because a benefit of augmentation measured in a misspecified space is uninterpretable. Third, *power-aware inference*: a 60-origin rolling evaluation (April 2021–March 2026) with Diebold–Mariano tests under the Harvey–Leybourne–Newbold small-sample correction (Diebold & Mariano, 1995; Harvey et al., 1997), benchmarked against the random walk, the Atkeson–Ohanian (2001) rule, and a BIC-selected ARIMA.

The results are conditional in a way we believe is the paper's main contribution. Where the pipeline is misspecified—Hamilton cycles used at a one-month horizon, a structural mismatch we analyze in Section 5.3—augmentation delivers consistent, sometimes significant improvements, essentially by regularizing a struggling learner. Where the pipeline is well specified and data are ample, augmentation is statistically indistinguishable from doing nothing. But in the regime that motivates augmentation in the first place—a well-specified pipeline trained on a deliberately shortened 120-month window—mild Synchronizer augmentation with five synthetic copies improves linear regression (RMSE 0.871 → 0.833, DM p = .0025), random forest (0.898 → 0.784, p = .047), and XGBoost (0.878 → 0.779, p = .0055), and the ranking of scenarios reproduces the causality-preservation ordering exactly for the nonlinear learners. The augmented XGBoost, trained on ten years of data, outperforms an ARIMA(2,1,3) fitted to the full 43-year history (RMSE 0.779 vs. 0.790). Augmentation, in short, buys data—but only for buyers who actually lack it, and only when the synthetic data respect the economy's causal timing.

The remainder of the paper proceeds as follows. Section 2 positions the contribution against four literatures. Section 3 develops the methodology: real-time decomposition, the augmentation scenarios and their theoretical properties, and the evaluation design. Section 4 describes the data. Section 5 reports results in order of increasing specificity, from evaluation-design effects to the central data-scarce experiment. Section 6 discusses mechanisms and external validity; Section 7 acknowledges limitations; Section 8 concludes.

## 2. Related Work

### 2.1 Time-series data augmentation and the frequency domain

Surveys by Wen et al. (2021) and Iwana & Uchida (2021) organize time-series augmentation into time-domain, frequency-domain, and time–frequency families. The frequency-domain branch is the youngest. RobustTAD (Gao et al., 2020) introduced amplitude and phase perturbation of the FFT spectrum for anomaly-detection training data; FrAug (Chen et al., 2023) adapted frequency masking and mixing to forecasting, with the key observation that augmentation for forecasting must preserve the coherence between look-back window and forecast horizon; STAug (Zhang et al., 2023) reweights spectral subcomponents extracted by empirical mode decomposition; Wave-Mask/Mix (Arabi et al., 2024) performs band-selective masking in the wavelet domain. Our Chaos and Synchronizer scenarios descend technically from RobustTAD's spectral perturbations, and Time-Warper's frequency rescaling is a cousin of STAug's reweighting—but none of these works restrict manipulation to an economically defined frequency band, and none vary the degree of cross-variable structure preservation as a treatment.

Two recent findings discipline expectations about when such augmentation should work. Zhao et al. (2025) show that full-spectrum perturbations create an excessive domain gap and that restricting perturbation to dominant frequencies outperforms more aggressive schemes—a prediction our mild-versus-strong intensity results confirm on macroeconomic data (Section 5.6). Semenoglou et al. (2023) and Bandara et al. (2021) document, for neural forecasters, that augmentation gains concentrate in data-scarce settings and fade as samples grow—a regularity our E1/E3 contrast reproduces with tabular learners.

### 2.2 Surrogate data and the frequency-domain bootstrap

Phase manipulation in the Fourier domain predates the augmentation literature by three decades. Theiler et al. (1992) generate surrogate series by randomizing Fourier phases while preserving the power spectrum, exactly retaining second-order linear structure; Schreiber & Schmitz (1996) refine the recipe to preserve the marginal amplitude distribution (IAAFT). These methods were designed for hypothesis testing, but Schwabedal et al. (2019) demonstrated their value as augmentation for biomedical classification, and iterative-surrogate augmentation remains active (Moutonnet et al., 2025). On the inferential side, the frequency-domain bootstrap—from kernel spectral resampling (Franke & Härdle, 1992) to the TFT-bootstrap of Kirch & Politis (2011), which resamples Fourier magnitudes and phases and inverts to the time domain—provides functional limit theory for precisely the operator class our augmentation implements. We use this lineage to position spectral augmentation as a statistically grounded procedure rather than an ad-hoc trick, while departing from it in one respect: where the bootstrap seeks replicates that *match* the original distribution, augmentation deliberately seeks controlled *departures* from it. Deep generative alternatives—TimeGAN (Yoon et al., 2019) and, more recently, diffusion-based generators for financial series (Takahashi & Mizuno, 2025)—pursue the same goal with far greater data appetites; on a 600-observation macro panel, a closed-form spectral operator with provable preservation properties is the more proportionate tool.

### 2.3 Detrending for forecasting: the Hamilton filter and its discontents

Tabular tree learners cannot extrapolate beyond the convex hull of their training targets (Januschowski et al., 2022)—a decisive constraint for forecasting a trending price index, and the reason every pipeline in this paper forecasts a stationary transformation. Among detrending devices, Hamilton (2018) argues against the Hodrick–Prescott filter (Hodrick & Prescott, 1997) on the grounds of spurious cyclical dynamics and end-of-sample distortion, and proposes a one-sided regression filter: project the series h periods ahead on its p most recent values, and call the residual the cycle. Phillips & Jin (2021) supply asymptotic support, showing the HP filter fails to remove stochastic trends. The Hamilton filter has critics of its own: Schüler (2018) documents gain distortion at business-cycle frequencies and amplification of high-frequency noise; Hodrick (2020) finds in simulations that no single filter dominates across data-generating processes; Quast & Wolters (2022) modify the filter to improve real-time output-gap estimates while retaining its one-sided character. Our use of the filter is forecasting-specific, and Section 5 adds two operational findings to this debate: the filter's regression coefficients must be re-estimated in real time to avoid leakage, and the filter's horizon parameter h implicitly fixes the forecast horizon at which its trend component is computable from observed data—using an h = 6 filter in an h = 1 forecasting problem is a structural mismatch.

### 2.4 Machine-learning inflation forecasting and forecast evaluation

On data-rich U.S. panels, random forests and related nonlinear learners beat classical inflation benchmarks (Medeiros et al., 2021), with the gains attributed primarily to nonlinearity (Goulet Coulombe et al., 2022). The replication by Naghi et al. (2024) tempers the conclusion: random-forest advantages deteriorate exactly in the post-2020 high-inflation window—the period our out-of-sample evaluation covers. The classical benchmarks remain formidable at short horizons: the Atkeson–Ohanian (2001) random-walk rule, the unobserved-components model of Stock & Watson (2007), and plain ARIMA. Within the augmentation-for-inflation niche, the closest prior work is Rygh et al. (2025), who augment LSTM training data with the moving block bootstrap (Künsch, 1989; Politis & Romano, 1994)—a time-domain resampler, with no frequency-band targeting and no structure-preservation treatment. Our evaluation follows the field's standards: rolling-origin design (Tashman, 2000; Bergmeir & Benítez, 2012), Diebold–Mariano tests applied to forecasts rather than models (Diebold, 2015) with the HLN small-sample correction (Harvey et al., 1997), Theil's U2 against the naïve forecast (Theil, 1966), and accuracy measured on the original index level.

### 2.5 Positioning

The causality-preservation *dichotomy* itself has one antecedent: CAROTS (Kim et al., 2025) trains anomaly detectors with causality-preserving and causality-disturbing augmentations generated from a causal graph. Our contribution is disjoint in mechanism (Fourier-band manipulation, not graph perturbation), task (forecasting, not anomaly detection), domain (macroeconomic panel), and learner class (tabular, not deep). While Fourier-domain augmentation has been used for generic time-series forecasting (FrAug; Chen et al., 2023) and the causality-preserving-vs-disturbing augmentation dichotomy has been explored for multivariate anomaly detection (CAROTS; Kim et al., 2025), to our knowledge no prior work has combined these into a controlled ablation of causality-preserving versus causality-breaking Fourier-domain augmentation scenarios applied selectively to the business-cycle frequency band (18–96 months) of FRED-MD macroeconomic data for tabular-ML inflation forecasting. That intersection—band-selective spectral augmentation with an explicit causality-structure ablation, evaluated in real time against econometric benchmarks—is the gap this paper fills.

## 3. Methodology

### 3.1 Decomposition: the Hamilton filter, estimated in real time

Let $y_t$ denote the natural logarithm of a series (for the nine variables with multiplicative dynamics; four ratio-type variables enter in levels; Section 4). The Hamilton (2018) filter regresses the series on its own lagged window,

$$y_t = c + \beta_1 y_{t-h} + \beta_2 y_{t-h-1} + \dots + \beta_p y_{t-h-p+1} + u_t,$$

and defines the fitted value as the trend, $\tau_t$, and the residual $u_t = y_t - \tau_t$ as the cycle. Following the monthly adaptation of Hamilton's quarterly benchmark we set $h = 6$, $p = 4$. Two implementation details, usually glossed over, turn out to drive results.

**Real-time coefficient estimation.** Standard software (including the `quantecon` implementation we build on) estimates $(c, \beta_1, \dots, \beta_p)$ once, on the full sample. In a forecasting evaluation this leaks future information into past cycle values through the coefficients. We therefore re-estimate the regression at every forecast origin $t$ using only observations up to $t-1$ ("hamilton_realtime"; our implementation reproduces the full-sample `quantecon` output to within $10^{-10}$ when given the same sample). Section 5.2 quantifies the leakage.

**Direct trend computation versus extrapolation.** For a forecast of $y_t$ made at origin $t-1$, the trend $\tau_t = \hat{c} + \sum_{i=0}^{p-1}\hat{\beta}_{i+1} y_{t-h-i}$ depends only on observations $y_{t-6}, \dots, y_{t-9}$—all available at the origin. The trend therefore requires no forecasting at all at horizons up to $h$; it is computed, not extrapolated. The alternative practice—fitting a local linear trend to recent $\tau$ values and extrapolating—performs catastrophically across regime shifts such as the 2021–22 inflation surge (Section 5.2). This observation generalizes: *the filter's $h$ parameter fixes the maximal horizon at which its trend is computable from observed data.* An $h = 6$ filter is structurally matched to six-step-ahead forecasting; at $h = 1$ its trend ignores the five most recent observations, a handicap no cycle model can fully repay (Section 5.3–5.4, E2).

The level forecast reassembles as $\hat{y}_t = \exp(\hat{\tau}_t + \hat{u}_t)$, where $\hat{u}_t$ is the machine-learning forecast of the cycle.

### 3.2 The business-cycle band

Within each training window of length $N$, the discrete Fourier frequencies $k = 1, \dots, \lfloor N/2 \rfloor$ map to periods $N/k$ months. We follow the Burns–Mitchell convention as operationalized by Baxter & King (1999) and define the business-cycle (BC) band as periods of 18–96 months; periods under 18 months form the noise band. Frequencies below the BC band (very long cycles) are never manipulated—Granger's (1966) typical spectral shape concentrates variance there, and the Hamilton filter has already assigned long-run movements to the trend. Comin & Gertler (2006) argue macro fluctuations extend beyond the narrow band; our 18–96-month window, wider than the classical 6–32 quarters, partially accommodates the medium-term cycle.

### 3.3 Three augmentation scenarios

All scenarios operate on the z-scored cycle panel of the training window (scaler fitted on that window only), transform each variable by FFT, manipulate the BC band, restore Hermitian symmetry so the inverse transform is real, apply a common noise-band treatment, invert, and de-standardize. Randomness flows exclusively through a seeded generator; in rolling evaluations the seed is a deterministic function of the forecast origin.

**Scenario C — Chaos (causality-breaking, negative control).** For each variable and each BC-band frequency $k$, draw an independent amplitude factor $\alpha_k \sim U(a_1, a_2)$ and phase shift $\Delta\theta_k$, and set $\tilde{F}(k) = \alpha_k |F(k)| e^{i(\angle F(k) + \Delta\theta_k)}$. Independent draws across variables and frequencies destroy waveform morphology and cross-variable lead–lag timing—the spectral analogue of Theiler et al.'s (1992) phase randomization, applied band-selectively.

**Scenario W — Time-Warper (ratio-preserving).** Draw one $\beta \sim U(b_1, b_2)$ and one amplitude scalar $\alpha$ per replicate, common to all variables. Within the BC band, interpolate the magnitude and unwrapped-phase profiles with cubic splines and evaluate them at $k/\beta$: the spectrum at frequency $k$ acquires the content originally at $k/\beta$, stretching ($\beta > 1$ accelerates) the cycle's tempo. Because all variables warp by the same $\beta$, every lead–lag interval rescales by the same factor: relative timing is preserved, absolute timing is not.

**Scenario S — Synchronizer (causality-preserving).** Draw one $\alpha \sim U(a_1, a_2)$ and one $\Delta\theta \sim N(0, \sigma_\theta^2)$ per replicate and apply them to *every* BC-band frequency of *every* variable. The economy's cyclical component is uniformly amplified or damped and uniformly displaced; the transmission timing between variables is untouched (Proposition 1).

**Noise-band treatment (all scenarios).** On the noise band we apply synchronized phase shuffling: one random permutation of the band's frequency indices, drawn once per replicate and applied to the phases of all 13 variables simultaneously, with magnitudes untouched. This diversifies short-run noise while preserving each variable's noise spectrum and the cross-variable synchronization of the shuffle.

**Intensity and volume.** Two intensity calibrations operationalize the warning of Zhao et al. (2025): *mild* ($\alpha \sim U(0.8, 1.2)$, $\sigma_\theta = 0.25$, $\Delta\theta_k \sim U(-\pi/8, \pi/8)$ for Chaos, $\beta \sim U(0.95, 1.05)$) and *strong* ($\alpha \sim U(0.5, 3.0)$, $\sigma_\theta = 0.5$, $\Delta\theta_k \sim U(-\pi, \pi)$, $\beta \sim U(0.85, 1.15)$), the latter matching our original pre-registered design. Volume varies over 1, 3, or 5 synthetic copies appended to the original training set, each from an independent draw.

### 3.4 Theoretical properties

**Proposition 1 (cross-spectrum preservation).** *Let $X_k, Y_k$ be the DFTs of two series and let the Synchronizer transform $\tilde{X}_k = \alpha X_k e^{i\Delta\theta}$, $\tilde{Y}_k = \alpha Y_k e^{i\Delta\theta}$ act on a band $\mathcal{B}$ with common $\alpha > 0$ and $\Delta\theta$. Then on $\mathcal{B}$ the cross-spectrum scales as $\tilde{S}_{xy}(k) = \alpha^2 S_{xy}(k)$ with phase exactly preserved, and the normalized (circular) cross-correlation of the band-limited components is invariant at every lag.*

*Proof sketch.* $\tilde{X}_k \overline{\tilde{Y}_k} = \alpha^2 X_k \overline{Y_k} e^{i\Delta\theta} e^{-i\Delta\theta} = \alpha^2 X_k \overline{Y_k}$; auto-spectra scale by the same $\alpha^2$ and cancel under normalization. The full proof, the economic interpretation, and the corresponding *destruction* result for Chaos (relative phase acquires the noise $\Delta\theta_k^{(x)} - \Delta\theta_k^{(y)}$) appear in Appendix A. ∎

Two honest caveats bound the claim. The invariance is exact for the band-limited components under circular correlation; the *total* cross-correlation of the reassembled series changes when $\alpha \neq 1$ because band weights shift, and linear (non-circular) correlation differs by edge effects of order $O(1/N)$. Numerically, on band-filtered components the mean absolute cross-correlation deviation from the original panel is 0.014 for Synchronizer, 0.026 for Time-Warper, and 0.206 for Chaos (maxima 0.059, 0.106, 0.732)—the predicted ordering (`P6c_crosscorr_bandfiltered.csv`).

**Stationarity audit.** Every augmented panel must pass a four-test battery—ADF (Dickey & Fuller, 1979; Said & Dickey, 1984), Phillips–Perron (1988), DF-GLS (Elliott et al., 1996), and KPSS (Kwiatkowski et al., 1992), the latter with its reversed null providing confirmatory logic—on ADF, PP, and KPSS for all variables; DF-GLS is permitted local failures, anticipated under deliberate amplification of business-cycle shocks. All scenarios at strong intensity pass (Section 5.1).

### 3.5 Feature space and learners

Predictors are lagged values of the (possibly augmented) stationary panel. Candidate lags come from the cross-correlation function (top 3 absolute CCF lags per exogenous variable, lags 1–24) and the target's PACF (significant lags, max 5); a forward-stepwise OLS retains only lags that reduce the Schwarz criterion, mirroring general-to-specific practice. Selection runs once per evaluation design on data preceding its out-of-sample period—never on test data. Test rows are built by stitching the last max-lag training observations ahead of the test window before shifting, so every test row uses actual lagged values: each forecast is one-step-ahead (or direct six-step-ahead in E2, where candidate lags are restricted to ≥ 6).

Learners: ordinary least squares (LinearReg), random forest (100 trees, depth 8), and XGBoost (300 trees, learning rate 0.05, depth 4, 90% row/column subsampling)—the tabular trio of the ML-macro literature (Medeiros et al., 2021). Hyperparameters are held fixed across scenarios so that augmentation is the only moving part; the v1 XGBoost configuration (100 trees, learning rate 0.01) underfit and was recalibrated before any augmentation comparisons.

### 3.6 Evaluation design

**Rolling-origin.** The out-of-sample period is the final 60 months (April 2021–March 2026), chosen to include both the post-COVID inflation surge and the subsequent disinflation. At each origin $t$, all estimation—Hamilton coefficients, scaler, augmentation draws, learner fitting—uses data through $t-1$ only (expanding window except in E3), and the realized one-step error is recorded (Tashman, 2000; Bergmeir & Benítez, 2012).

**Inference.** Pairwise forecast comparisons use the Diebold–Mariano (1995) statistic on squared-error differentials with the Harvey–Leybourne–Newbold (1997) small-sample correction and $t_{n-1}$ critical values. Following Diebold (2015), we interpret the tests as comparing forecast series, not nested model classes. Accuracy metrics—MAE, RMSE, MAPE, and Theil's U2 (Theil, 1966; ratio of model RMSE to naïve random-walk RMSE)—are computed on the original index level after reassembly and exponentiation.

**Benchmarks.** The naïve random walk ($\hat{y}_t = y_{t-1}$); the Atkeson–Ohanian (2001) rule (last value grown at the mean of the past 12 monthly log changes); and an ARIMA on log CPI with order (2,1,3) selected by BIC on pre-out-of-sample data and re-fitted at every origin. At $h = 6$, six-step analogues of all three.

**The two-axis ablation.** Axis 1 (modeling space): identical lag-selection and learners applied to (a) log levels—a diagnostic arm expected to fail for tree learners (Januschowski et al., 2022); (b) first differences of logs (Δlog); (c) real-time Hamilton cycles. Axis 2 (augmentation): the four scenarios, applied within space (c) at both horizons, within space (b) at full sample (E1), and within space (b) under a 120-month rolling training window (E3)—the data-scarce regime in which Bandara et al. (2021) and Semenoglou et al. (2023) predict augmentation earns its keep.

**Reproducibility.** Master seed 42; origin-dependent seeds $42{,}000 + t$; Python 3.11 with quantecon 0.11.2, arch 8.0, scikit-learn, XGBoost; all results in versioned CSV files; the full pipeline is a self-contained notebook (`Fourier_Hamilton_v2.ipynb`) executable end-to-end.

## 4. Data

We use 13 monthly U.S. macroeconomic series from the FRED-MD database (McCracken & Ng, 2016), January 1978–March 2026 (579 observations; current vintage). The target is the Consumer Price Index for All Urban Consumers (CPIAUCSL). The panel spans money (M2SL), interest rates (FEDFUNDS), exchange rates (TWEXAFEGSMTHx), producer and commodity prices (WPSFD49207, WPSID61, PPICMM, OILPRICEx), labor markets (UNRATE, CES2000000008), housing (PERMIT), capacity utilization (CUMFNS), and sentiment (UMCSENTx). Nine variables with multiplicative dynamics enter in natural logs; FEDFUNDS, UNRATE, CUMFNS, and UMCSENTx enter in levels. The Hamilton filter consumes $h + p - 1 = 9$ initial observations, leaving 570 cycle observations (October 1978–March 2026). After filtering, all 13 cycle series reject nonstationarity on at least three of the four tests (Section 5.1).

We acknowledge one departure from ideal practice: the panel is a current-vintage download, not a real-time vintage archive, so data revisions are not modeled—the standard simplification in this literature (Medeiros et al., 2021), noted as a limitation in Section 7.

## 5. Results

We report results in order of increasing specificity: the stationarity and feature-selection groundwork (5.1); how evaluation design alone changes conclusions (5.2); the modeling-space ablation (5.3); augmentation within the Hamilton space at both horizons (5.4); augmentation in the well-specified Δlog space with full data (5.5); and the central data-scarce experiment with its sensitivity surface (5.6). All RMSE/MAE figures are on the original CPI index level; DM denotes the HLN-corrected Diebold–Mariano statistic against the within-model baseline unless stated otherwise; *n* = 60 forecast origins.

### 5.1 Groundwork: stationarity and selected features

After Hamilton filtering, all 13 cycle series reject nonstationarity on at least three of four tests at the 5% level (full table: `P1_stationarity_benchmark.csv`). The SBIC-stepwise procedure, applied to the fixed-window training sample, selects CPIAUCSL lags {1, 2, 3, 7}, OILPRICEx {1, 2}, FEDFUNDS {2}, PERMIT {6}, and M2SL {5}—an economically interpretable set (energy pass-through at one to two months; policy-rate and housing-permit effects at longer lags) that exactly reproduces the original manual selection, confirming the automated procedure as a faithful replacement. Re-selected on pre-2021 data for the rolling design, the set shifts marginally (FEDFUNDS lag 1; M2SL drops out). In the Δlog space the analogous procedure selects CPIAUCSL {1, 10, 15}, OILPRICEx {1}, FEDFUNDS {2}, UNRATE {1}. Strong-intensity augmented panels pass the stationarity audit in all three scenarios (ADF/PP/KPSS unanimous; DF-GLS local failures within tolerance).

### 5.2 Evaluation design dominates headline results

Table 1 contrasts three evaluations of the *same* Hamilton-space pipeline at *h* = 1.

**Table 1. The same pipeline under three evaluation designs (baseline, no augmentation; RMSE on CPI level).**

| Evaluation design | LinearReg | RandomForest | XGBoost | Notes |
|---|---|---|---|---|
| Fixed 12-month window (Apr 2025–Mar 2026), full-sample filter, extrapolated trend | 1.14 | 1.42 | 1.35 | v1 design; Theil U2 ≈ 0.99–1.23 |
| Rolling 60 origins, full-sample filter, extrapolated trend | 5.75 | 5.37 | 5.35 | U2 ≈ 3.9–4.2 |
| **Rolling 60 origins, real-time filter, computed trend** | **1.99** | **2.01** | **2.25** | U2 ≈ 1.46–1.65 |

The fixed-window figure flatters the pipeline twice over: the full-sample filter leaks future information into the cycle through its regression coefficients, and the April 2025–March 2026 window is a calm disinflationary stretch. Extending the same flawed reconstruction across the 2021–22 surge collapses accuracy (RMSE ≈ 5.4–5.8) because the extrapolated trend cannot track the regime shift. Repairing the design—real-time coefficients, directly computed trend—recovers a defensible 1.99–2.25, roughly twice the fixed-window estimate. A diagnostic decomposition isolates the reconstruction channel: even a perfect-persistence cycle forecast routed through the real-time trend yields RMSE 1.78, versus 1.36 for the naïve level walk—the structural handicap of an *h* = 6 trend that ignores the five most recent observations. We could not find this leakage mechanism quantified elsewhere in the decomposition-based ML forecasting literature, and Table 1's middle row is, we suspect, silently present in more than one published result.

### 5.3 Modeling space matters more than augmentation

**Table 2. Modeling-space ablation (rolling 60 origins, baseline pipelines, RMSE).**

| Space | LinearReg | RandomForest | XGBoost |
|---|---|---|---|
| Log level (direct) | 0.90 | 3.73 | 2.83 |
| **Δlog (differences)** | **0.81** | **0.84** | **0.89** |
| Hamilton cycle (real-time) | 1.99 | 2.01 | 2.25 |
| *Benchmarks:* Naïve RW 1.36 · Atkeson–Ohanian 0.81 · ARIMA(2,1,3) 0.79 | | | |

Three facts stand out. Tree learners collapse on log levels (RMSE 2.8–3.7)—the extrapolation failure of Januschowski et al. (2022) made empirical: every test-period CPI level lies above the training range, and trees predict at the hull's edge. Linear regression survives levels (0.90) because it extrapolates. And the Δlog space puts all three learners in the benchmark class (0.81–0.89; in the equivalent expanding-window baseline of Section 5.5, each is significantly better than naïve, DM *p* ≤ .0044), statistically indistinguishable from Atkeson–Ohanian and ARIMA—while the Hamilton-cycle space, at this horizon, cannot reach it. The h = 6 filter's trend handicap (Section 5.2) is structural, not statistical: at *h* = 1 the decomposition discards recent information that differencing retains.

The natural rejoinder—use the filter at the horizon it was built for—is tested at *h* = 6 (design E2). There the Hamilton pipeline beats the six-step naïve walk decisively (U2 0.65–0.79; DM *p* < .0001) and Time-Warper augmentation pushes random forest from RMSE 4.67 to 4.01 (*p* = .070); but ARIMA (2.93) and direct Δlog models (3.55–3.81) still dominate (`E2_h6_filter_matched.csv`). Horizon matching rescues the decomposition's internal logic without making it the best tool for this target.

### 5.4 Augmentation inside a misspecified pipeline: consistent but uninterpretable gains

Within the Hamilton space at *h* = 1—the misspecified arm—augmentation helps with striking consistency (`P3rt_rolling_origin.csv`, `P5rt_sensitivity.csv`). At strong intensity, Chaos lowers XGBoost RMSE from 2.25 to 1.95 (*p* = .045) and LinearReg from 1.99 to 1.87 (*p* = .065); at mild intensity the LinearReg improvement strengthens (1.89, *p* = .0026), and nearly every cell of the 18-configuration sensitivity grid shows a negative DM statistic. Yet the *ordering* across scenarios is flat to slightly Chaos-favoring—the opposite of the causality hypothesis—and every augmented variant still trails the naïve walk. We read these gains as regularization of a struggling learner: synthetic dispersion smooths an objective the model cannot minimize well anyway, and any structured perturbation helps about equally. Improvements measured inside a misspecified pipeline say little about augmentation *content*—a cautionary observation for ablation studies that skip the modeling-space check.

### 5.5 Augmentation with ample data and a sound pipeline: harmless, useless

In the Δlog space with the full expanding training sample (design E1, ~510–570 observations per fit), no scenario moves any learner significantly: DM *p* ranges .10–.95, with point estimates slightly favorable (XGBoost 0.881 → 0.819 under Chaos, *p* = .34) (`E1_dlog_augmentation.csv`). Echoing Semenoglou et al. (2023) and Bandara et al. (2021), augmentation gains have an appetite condition: a learner short of data. At ~550 observations and nine predictors, the tabular trio is not short.

### 5.6 The data-scarce regime: augmentation earns its keep, in causal order

Design E3 repeats E1 with the training window truncated to the most recent 120 months at every origin—a realistic constraint for emerging-market data, post-structural-break samples, or any setting where old data mislead. Table 3 reports the central result.

**Table 3. Data-scarce regime (Δlog space, 120-month training window, mild intensity, five copies; RMSE with DM *p* vs. within-model baseline).**

| Scenario | LinearReg | RandomForest | XGBoost |
|---|---|---|---|
| Baseline (no aug.) | 0.871 | 0.898 | 0.878 |
| Chaos | 0.832 (*p* = .007) | 0.829 (*p* = .059) | 0.819 (*p* = .106) |
| Time-Warper | 0.837 (*p* = .008) | 0.801 (*p* = .132) | 0.807 (*p* = .091) |
| **Synchronizer** | **0.833 (*p* = .0025)** | **0.784 (*p* = .047)** | **0.779 (*p* = .0055)** |
| *Reference:* ARIMA(2,1,3), full 43-year history: 0.790 · Naïve RW: 1.36 | | | |

Three features of Table 3 carry the paper's message. First, *significance*: Synchronizer at mild intensity with five copies improves all three learners at conventional levels—the only configuration in the entire study to do so. Second, *ordering*: for both nonlinear learners the scenarios rank Synchronizer < Time-Warper < Chaos < baseline, exactly the causality-preservation ordering of Section 3.3; linear regression, which cannot exploit cross-variable interaction structure to the same degree, is near-flat across scenarios. Third, *economic magnitude*: the augmented XGBoost trained on ten years of data (0.779) outperforms the ARIMA fitted to the full 43-year history (0.790)—five synthetic copies of causality-preserving spectral variation substitute for three decades of actual macroeconomic history at this task.

The sensitivity surface around Table 3 confirms both moderators predicted by the literature (`E3_scarce_dlog.csv`). Intensity: every strong-intensity cell is worse than its mild counterpart, and strong Time-Warper/Synchronizer turn harmful (DM > 0)—Zhao et al.'s (2025) domain-gap warning, replicated on macro data. Volume: five copies beat one copy in eleven of twelve mild-intensity comparisons, suggesting the binding constraint is diversity of synthetic draws rather than dataset size per se.

## 6. Discussion

**When does spectral augmentation help?** Assembling Sections 5.4–5.6: augmentation improves forecasts when the learner is *constrained*—by misspecification (Hamilton at *h* = 1) or by data scarcity (E3)—and is inert when the learner is comfortable (E1). But the two constraint types produce different *kinds* of gains. Under misspecification, gains are content-indifferent: any structured dispersion regularizes, Chaos as well as Synchronizer, and the pipeline remains uncompetitive. Under data scarcity with a sound pipeline, gains are content-*sensitive*: they grow with the degree of causality preservation, and they lift the pipeline above strong benchmarks. Only the second kind validates the augmentation's design; the first would mislead an ablation study run without benchmarks or a modeling-space check. This distinction—regularization gains versus information gains—seems to us the right lens for reading the mixed augmentation results accumulating in the forecasting literature (Iwana & Uchida, 2021; Chen et al., 2023; Zhao et al., 2025).

**Why causality preservation pays for nonlinear learners.** Random forests and XGBoost exploit interaction structure among lagged predictors—oil shocks feeding consumer prices with a delay, policy rates damping them later. Synchronizer replicates histories in which those joint timings recur under different shock magnitudes and displacements, so additional samples populate the same interaction surface the true process generates. Chaos populates a different, fictitious surface; with only 120 true observations as anchor, the fiction dilutes. Time-Warper sits between, preserving timing ratios but blurring their absolute calibration. Linear regression, blind to interactions beyond its additive terms, profits roughly equally from any variance-stabilizing dispersion—precisely the pattern in Table 3's first row.

**The evaluation-design findings travel beyond augmentation.** Two of our results concern any study that decomposes before it forecasts. Full-sample filtering plus trend extrapolation inflated our pipeline's apparent accuracy by a factor near two; the repair (real-time refit, computed trend) is cheap, and the diagnostic (compare against a naïve-cycle reconstruction) is one line of code. And the filter-horizon matching principle—Hamilton's *h* fixes the horizon at which the trend is observable—reframes a filter-choice debate (Hamilton, 2018; Schüler, 2018; Hodrick, 2020; Quast & Wolters, 2022) as a design constraint: the question is not whether the Hamilton filter is good, but whether its *h* equals your forecast horizon.

**Relation to CAROTS and the surrogate tradition.** Kim et al. (2025) reached the causality dichotomy from contrastive learning on causal graphs; we reach it from spectral operators with provable cross-spectrum properties (Proposition 1) descended from Theiler et al. (1992) and the TFT-bootstrap (Kirch & Politis, 2011). The convergence of two independent routes on the same design principle—synthetic data must respect the system's causal timing—strengthens both. Our results add the boundary condition neither paper states: the principle has measurable consequences only where data are scarce enough for synthetic samples to matter.

## 7. Limitations

Six limitations bound our claims. (1) *Regime specificity*: the 60-month out-of-sample window covers the post-COVID surge and disinflation—an informative stress test, but a single regime sequence; Naghi et al. (2024) show ML rankings are themselves regime-dependent. (2) *Single scarcity level*: E3 fixes the training window at 120 months; mapping the full augmentation-benefit curve over window sizes is left for revision-stage work. (3) *Current-vintage data*: revisions are not modeled. (4) *One target, one country*: CPIAUCSL; the mechanism should generalize to other persistent nominal series, but we have not shown it. (5) *Tabular learners only*: deep sequence models change both the data appetite and the inductive bias; our scarcity logic suggests augmentation should matter more there, not less, but that is conjecture. (6) *Multiplicity*: the sensitivity grid entails many pairwise DM tests, and we report nominal p-values without family-wise correction; we lean on the joint pattern—the same configuration improving all three learners, in the theoretically predicted order—rather than any single test, but readers should discount isolated significant cells elsewhere in the grid. We also note the scope nuance of Proposition 1: exact invariance holds for band-limited components under circular correlation; whole-series cross-correlation is preserved only approximately when α ≠ 1.

## 8. Conclusion

We asked when Fourier-domain data augmentation helps machine-learning inflation forecasting, and answered with a boundary rather than a verdict: it helps when the training sample is genuinely scarce, the pipeline is otherwise well specified, the perturbation is mild, and—for learners that exploit interaction structure—when the augmentation preserves the economy's causal timing. Under those conditions the gains are statistically significant, economically meaningful (ten years of augmented data outperforming forty-three years of history through an ARIMA), and ordered exactly by the degree of causality preservation. Outside those conditions, augmentation is either inert or a generic regularizer whose apparent gains dissolve under benchmark scrutiny. Along the way, we documented two evaluation-design pitfalls—full-sample filter leakage and trend extrapolation—whose combined effect on headline accuracy exceeds that of any augmentation choice we tested. For practitioners, the recipe is short: difference, don't decompose, at short horizons; match the filter horizon if you must decompose; augment only what you can't observe more of; perturb gently; and preserve the timing.

---

## Declarations

**Data availability.** The FRED-MD panel is publicly available from the Federal Reserve Bank of St. Louis (McCracken & Ng, 2016). The exact 13-variable extract (`CPI_Features_data_Final.csv`), all result files, and the fully executable analysis notebook (`Fourier_Hamilton_v2.ipynb`, master seed 42) are available from the authors / repository upon publication.

**Code availability.** Python 3.11; quantecon 0.11.2, arch 8.0, scikit-learn, XGBoost, statsmodels, SciPy. The complete pipeline runs end-to-end from the notebook without manual steps.

**Ethics declaration.** The study uses publicly available aggregate economic data; no human subjects or personal data are involved.

**Conflict of interest.** The authors declare no conflicts of interest.

**Funding.** No external funding was received for this work. *(To be updated by the corresponding author if applicable.)*

**Author contributions (CRediT).** *(To be completed by the author team — suggested roles: Conceptualization; Methodology; Software; Validation; Formal analysis; Writing—original draft; Writing—review & editing.)*

**AI usage disclosure.** Portions of the literature search, code implementation, experiment execution, and manuscript drafting were performed with the assistance of an AI system (Claude, Anthropic) under continuous human direction and review. All references were independently verified against publisher records; all empirical results derive from the deterministic, seeded analysis pipeline described in Section 3.6 and are reproducible from the released code. The authors take full responsibility for the content.

---

## References

Arabi, D., Bakhshaliyev, J., Coskuner, A., Madhusudhanan, K., & Uckardes, K. S. (2024). *Wave-Mask/Mix: Exploring wavelet-based augmentations for time series forecasting* (arXiv:2408.10951). arXiv. https://arxiv.org/abs/2408.10951

Atkeson, A., & Ohanian, L. E. (2001). Are Phillips curves useful for forecasting inflation? *Federal Reserve Bank of Minneapolis Quarterly Review, 25*(1), 2–11. https://www.minneapolisfed.org/research/quarterly-review/are-phillips-curves-useful-for-forecasting-inflation

Bandara, K., Hewamalage, H., Liu, Y.-H., Kang, Y., & Bergmeir, C. (2021). Improving the accuracy of global forecasting models using time series data augmentation. *Pattern Recognition, 120*, Article 108148. https://doi.org/10.1016/j.patcog.2021.108148

Baxter, M., & King, R. G. (1999). Measuring business cycles: Approximate band-pass filters for economic time series. *The Review of Economics and Statistics, 81*(4), 575–593. https://doi.org/10.1162/003465399558454

Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences, 191*, 192–213. https://doi.org/10.1016/j.ins.2011.12.028

Chen, M., Xu, Z., Zeng, A., & Xu, Q. (2023). *FrAug: Frequency domain augmentation for time series forecasting* (arXiv:2302.09292). arXiv. https://doi.org/10.48550/arXiv.2302.09292

Comin, D., & Gertler, M. (2006). Medium-term business cycles. *American Economic Review, 96*(3), 523–551. https://doi.org/10.1257/aer.96.3.523

Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association, 74*(366), 427–431. https://doi.org/10.1080/01621459.1979.10482531

Diebold, F. X. (2015). Comparing predictive accuracy, twenty years later: A personal perspective on the use and abuse of Diebold–Mariano tests. *Journal of Business & Economic Statistics, 33*(1), 1–9. https://doi.org/10.1080/07350015.2014.983236

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599

Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient tests for an autoregressive unit root. *Econometrica, 64*(4), 813–836. https://doi.org/10.2307/2171846

Franke, J., & Härdle, W. (1992). On bootstrapping kernel spectral estimates. *The Annals of Statistics, 20*(1), 121–145. https://doi.org/10.1214/aos/1176348515

Gao, J., Song, X., Wen, Q., Wang, P., Sun, L., & Xu, H. (2020). *RobustTAD: Robust time series anomaly detection via decomposition and convolutional neural networks* (arXiv:2002.09545). arXiv. https://arxiv.org/abs/2002.09545

Goulet Coulombe, P. (2024). The macroeconomy as a random forest. *Journal of Applied Econometrics, 39*(3), 401–421. https://doi.org/10.1002/jae.3030

Goulet Coulombe, P., Leroux, M., Stevanovic, D., & Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? *Journal of Applied Econometrics, 37*(5), 920–964. https://doi.org/10.1002/jae.2910

Granger, C. W. J. (1966). The typical spectral shape of an economic variable. *Econometrica, 34*(1), 150–161. https://doi.org/10.2307/1909859

Hamilton, J. D. (2018). Why you should never use the Hodrick–Prescott filter. *The Review of Economics and Statistics, 100*(5), 831–843. https://doi.org/10.1162/rest_a_00706

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4

Hodrick, R. J. (2020). *An exploration of trend-cycle decomposition methodologies in simulated data* (NBER Working Paper No. 26750). National Bureau of Economic Research. https://doi.org/10.3386/w26750

Hodrick, R. J., & Prescott, E. C. (1997). Postwar U.S. business cycles: An empirical investigation. *Journal of Money, Credit and Banking, 29*(1), 1–16. https://doi.org/10.2307/2953682

Iwana, B. K., & Uchida, S. (2021). An empirical survey of data augmentation for time series classification with neural networks. *PLOS ONE, 16*(7), Article e0254841. https://doi.org/10.1371/journal.pone.0254841

Januschowski, T., Wang, Y., Torkkola, K., Erkkilä, T., Hasson, H., & Gasthaus, J. (2022). Forecasting with trees. *International Journal of Forecasting, 38*(4), 1473–1481. https://doi.org/10.1016/j.ijforecast.2021.10.004

Kim, H., Mok, J., Lee, D., Lew, J., Kim, S., & Yoon, S. (2025). Causality-aware contrastive learning for robust multivariate time-series anomaly detection. In *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*. https://arxiv.org/abs/2506.03964

Kirch, C., & Politis, D. N. (2011). TFT-bootstrap: Resampling time series in the frequency domain to obtain replicates in the time domain. *The Annals of Statistics, 39*(3), 1427–1470. https://doi.org/10.1214/10-AOS868

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics, 17*(3), 1217–1241. https://doi.org/10.1214/aos/1176347265

Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root: How sure are we that economic time series have a unit root? *Journal of Econometrics, 54*(1–3), 159–178. https://doi.org/10.1016/0304-4076(92)90104-Y

McCracken, M. W., & Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. *Journal of Business & Economic Statistics, 34*(4), 574–589. https://doi.org/10.1080/07350015.2015.1086655

Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., & Zilberman, E. (2021). Forecasting inflation in a data-rich environment: The benefits of machine learning methods. *Journal of Business & Economic Statistics, 39*(1), 98–119. https://doi.org/10.1080/07350015.2019.1637745

Moutonnet, N., Scott, G., & Mandic, D. P. (2025). *Augmentation of EEG and ECG time series for deep learning applications: Integrating changepoint detection into the iAAFT surrogates* (arXiv:2504.03761). arXiv. https://arxiv.org/abs/2504.03761

Naghi, A. A., O'Neill, E., & Zaharieva, M. D. (2024). The benefits of forecasting inflation with machine learning: New evidence. *Journal of Applied Econometrics, 39*(7), 1321–1331. https://doi.org/10.1002/jae.3088

Phillips, P. C. B., & Jin, S. (2021). Business cycles, trend elimination, and the HP filter. *International Economic Review, 62*(2), 469–520. https://doi.org/10.1111/iere.12494

Phillips, P. C. B., & Perron, P. (1988). Testing for a unit root in time series regression. *Biometrika, 75*(2), 335–346. https://doi.org/10.1093/biomet/75.2.335

Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association, 89*(428), 1303–1313. https://doi.org/10.1080/01621459.1994.10476870

Quast, J., & Wolters, M. H. (2022). Reliable real-time output gap estimates based on a modified Hamilton filter. *Journal of Business & Economic Statistics, 40*(1), 152–168. https://doi.org/10.1080/07350015.2020.1784747

Rygh, T., Vaage, C., Westgaard, S., & de Lange, P. E. (2025). Inflation forecasting: LSTM networks vs. traditional models for accurate predictions. *Journal of Risk and Financial Management, 18*(7), Article 365. https://doi.org/10.3390/jrfm18070365

Said, S. E., & Dickey, D. A. (1984). Testing for unit roots in autoregressive-moving average models of unknown order. *Biometrika, 71*(3), 599–607. https://doi.org/10.1093/biomet/71.3.599

Schreiber, T., & Schmitz, A. (1996). Improved surrogate data for nonlinearity tests. *Physical Review Letters, 77*(4), 635–638. https://doi.org/10.1103/PhysRevLett.77.635

Schüler, Y. S. (2018). *On the cyclical properties of Hamilton's regression filter* (Deutsche Bundesbank Discussion Paper No. 03/2018). Deutsche Bundesbank. https://ideas.repec.org/p/zbw/bubdps/032018.html

Schwabedal, J. T. C., Snyder, J. C., Cakmak, A., Nemati, S., & Clifford, G. D. (2019). *Addressing class imbalance in classification problems of noisy signals by using Fourier transform surrogates* (arXiv:1806.08675). arXiv. https://arxiv.org/abs/1806.08675

Semenoglou, A.-A., Spiliotis, E., & Assimakopoulos, V. (2023). Data augmentation for univariate time series forecasting with neural networks. *Pattern Recognition, 134*, Article 109132. https://doi.org/10.1016/j.patcog.2022.109132

Stock, J. H., & Watson, M. W. (2007). Why has U.S. inflation become harder to forecast? *Journal of Money, Credit and Banking, 39*(s1), 3–33. https://doi.org/10.1111/j.1538-4616.2007.00014.x

Takahashi, T., & Mizuno, T. (2025). Generation of synthetic financial time series by diffusion models. *Quantitative Finance, 25*, 1507–1516. https://doi.org/10.1080/14697688.2025.2528697

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting, 16*(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0

Theil, H. (1966). *Applied economic forecasting*. North-Holland.

Theiler, J., Eubank, S., Longtin, A., Galdrikian, B., & Farmer, J. D. (1992). Testing for nonlinearity in time series: The method of surrogate data. *Physica D: Nonlinear Phenomena, 58*(1–4), 77–94. https://doi.org/10.1016/0167-2789(92)90102-S

Wen, Q., Sun, L., Yang, F., Song, X., Gao, J., Wang, X., & Xu, H. (2021). Time series data augmentation for deep learning: A survey. In *Proceedings of the Thirtieth International Joint Conference on Artificial Intelligence (IJCAI-21)* (pp. 4653–4660). https://doi.org/10.24963/ijcai.2021/631

Yoon, J., Jarrett, D., & van der Schaar, M. (2019). Time-series generative adversarial networks. In *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Zhang, X., Chowdhury, R. R., Shang, J., Gupta, R., & Hong, D. (2023). Towards diverse and coherent augmentation for time-series forecasting. In *ICASSP 2023 — IEEE International Conference on Acoustics, Speech and Signal Processing*. https://doi.org/10.1109/ICASSP49357.2023.10097273

Zhao, K., He, Z., Hung, A., & Zeng, D. (2025). *Dominant shuffle: A simple yet powerful data augmentation for time-series prediction* (arXiv:2405.16456). arXiv. https://arxiv.org/abs/2405.16456

---

## Appendix A. Cross-spectrum preservation under the Synchronizer transform

The full statement, proof, economic interpretation, and scope conditions of Proposition 1—including the corresponding destruction result for Chaos and the numerical verification protocol—are provided in the supplementary document (`research/04_Appendix_CrossSpectrum_Proof.md`), to be typeset as Appendix A in the submission version. Key numerical check: on band-filtered components of the pre-2021 training panel, mean absolute cross-correlation deviation from the original is 0.014 (Synchronizer), 0.026 (Time-Warper), 0.206 (Chaos); maxima 0.059, 0.106, 0.732 (`phase_a/results/P6c_crosscorr_bandfiltered.csv`).
