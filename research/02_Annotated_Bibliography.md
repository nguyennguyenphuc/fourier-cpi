# Stage 1 — Annotated Bibliography (Verified)
*~40 nguồn chính đã xác minh qua publisher/DOI/RePEc/arXiv/Semantic Scholar. IRON RULE: nguồn không kiểm chứng được = loại. 0 fabrication.*

## A. Surveys & taxonomy — Time-series data augmentation (RQ1)

1. **Wen, Q., Sun, L., Yang, F., Song, X., Gao, J., Wang, X., & Xu, H. (2021).** Time series data augmentation for deep learning: A survey. *IJCAI-21*, 4653–4660. DOI 10.24963/ijcai.2021/631; arXiv:2002.12478. [Top-tier conf] — Taxonomy chuẩn: time-domain / frequency-domain (amp+phase perturbation) / time-frequency. Định vị 3 kịch bản của ta trong nhánh frequency-domain. ✅ verified (arXiv + IJCAI proceedings).
2. **Iwana, B. K., & Uchida, S. (2021).** An empirical survey of data augmentation for time series classification with neural networks. *PLOS ONE, 16*(7), e0254841. DOI 10.1371/journal.pone.0254841. [Q1] — Benchmark 12 phương pháp × 128 datasets: augmentation **có thể làm giảm accuracy**, hiệu quả phụ thuộc method+dataset. Scope là classification — phải flag khi trích. ✅ verified.

## B. Frequency-domain augmentation methods (RQ1 core)

3. **Chen, M., Xu, Z., Zeng, A., & Xu, Q. (2023).** FrAug: Frequency domain augmentation for time series forecasting. arXiv:2302.09292. [Preprint, widely cited] — FreqMask/FreqMix cho forecasting; bảo toàn data–label coherence; mạnh ở few-shot. **Đối thủ trực tiếp nhất — bắt buộc cite & phân biệt** (không macro, không band-selective, không causality ablation). ✅ verified (arXiv + OpenReview).
4. **Gao, J., Song, X., Wen, Q., Wang, P., Sun, L., & Xu, H. (2020).** RobustTAD: Robust time series anomaly detection via decomposition and convolutional neural networks. arXiv:2002.09545 (KDD MiLeTS 2020). [Workshop] — Nguồn gốc kỹ thuật của amplitude/phase perturbation trong FFT domain cho ML. Tổ tiên của "Chaos" và "Synchronizer". ✅ verified.
5. **Zhang, X., Chowdhury, R. R., Shang, J., Gupta, R., & Hong, D. (2023).** Towards diverse and coherent augmentation for time-series forecasting (STAug). *ICASSP 2023*. DOI 10.1109/ICASSP49357.2023.10097273; arXiv:2303.14254. — EMD + random reweighting spectral subcomponents; họ hàng của "Time-Warper". ✅ verified.
6. **Zhao, K., He, Z., Hung, A., & Zeng, D. (2025).** Dominant shuffle: A simple yet powerful data augmentation for time-series prediction. arXiv:2405.16456. [Preprint — ⚠️ BỊ REJECT khỏi ICLR 2025 theo OpenReview, KHÔNG cite như conference paper] — **Full-spectrum noise tạo domain gap quá lớn và LÀM HẠI**; chỉ perturbation giới hạn vào dominant frequencies mới giúp. **Tiên đoán lý thuyết cho nghịch lý của ta** (Chaos hại Linear Regression). ✅ verified (OpenReview + arXiv).
7. **Arabi, D., Bakhshaliyev, J., Coskuner, A., Madhusudhanan, K., & Uckardes, K. S. (2024).** Wave-Mask/Mix: Exploring wavelet-based augmentations for time series forecasting. arXiv:2408.10951. [Preprint] — Band-selective (wavelet) augmentation precedent; per-channel độc lập, không cross-correlation. ✅ verified.

## C. Augmentation giúp/hại — forecasting-specific (RQ1)

8. **Bandara, K., Hewamalage, H., Liu, Y.-H., Kang, Y., & Bergmeir, C. (2021).** Improving the accuracy of global forecasting models using time series data augmentation. *Pattern Recognition, 120*, 108148. DOI 10.1016/j.patcog.2021.108148. [Q1] — GRATIS/MBB/DBA: augmentation giúp nhiều nhất ở **data-scarce settings**. ✅ verified.
9. **Semenoglou, A.-A., Spiliotis, E., & Assimakopoulos, V. (2023).** Data augmentation for univariate time series forecasting with neural networks. *Pattern Recognition, 134*, 109132. DOI 10.1016/j.patcog.2022.109132. [Q1] — Lợi ích augmentation **co lại khi train set lớn lên**; có điều kiện, không bảo đảm. ✅ verified.

## D. Surrogate data — tổ tiên thống kê của phase manipulation (RQ1/RQ-bridge)

10. **Theiler, J., Eubank, S., Longtin, A., Galdrikian, B., & Farmer, J. D. (1992).** Testing for nonlinearity in time series: The method of surrogate data. *Physica D, 58*(1–4), 77–94. DOI 10.1016/0167-2789(92)90102-S. [Q1, foundational] — Phase-randomized surrogates: random hóa pha giữ nguyên power spectrum → giữ nguyên tính chất tuyến tính bậc 2. Nền tảng lý thuyết cho "Chaos". ✅ verified.
11. **Schreiber, T., & Schmitz, A. (1996).** Improved surrogate data for nonlinearity tests. *Physical Review Letters, 77*(4), 635–638. DOI 10.1103/PhysRevLett.77.635. [Q1] — IAAFT: giữ cả spectrum + phân phối biên độ. Liên quan "Synchronizer". ✅ verified.
12. **Schwabedal, J. T. C., Snyder, J. C., Cakmak, A., Nemati, S., & Clifford, G. D. (2019).** Addressing class imbalance in classification problems of noisy signals by using Fourier transform surrogates. arXiv:1806.08675. [Preprint] — Chứng minh đầu tiên surrogate-as-augmentation (+7% F1, biomedical). Lineage của "Chaos". ✅ verified.
13. **Moutonnet, N., Scott, G., & Mandic, D. P. (2025).** Augmentation of EEG and ECG time series for deep learning applications: Integrating changepoint detection into the iAAFT surrogates. arXiv:2504.03761. [Preprint] — IAAFT-as-augmentation hiện đại; biomedical. ✅ verified.

## E. Hamilton filter & detrending (RQ2)

14. **Hamilton, J. D. (2018).** Why you should never use the Hodrick–Prescott filter. *Review of Economics and Statistics, 100*(5), 831–843. DOI 10.1162/rest_a_00706. [Q1] — Nguồn nền tảng: regression filter h, p; one-sided. ✅ verified.
15. **Schüler, Y. S. (2018).** On the cyclical properties of Hamilton's regression filter. Deutsche Bundesbank Discussion Paper 03/2018. [WP — LƯU Ý: Bundesbank, KHÔNG phải ECB] — Phê phán chính: gain distortion ở business-cycle frequencies, khuếch đại nhiễu cao tần → biện minh cho việc ta giới hạn FFT manipulation vào dải 18–96 tháng. ✅ verified (RePEc + SSRN).
16. **Quast, J., & Wolters, M. H. (2022).** Reliable real-time output gap estimates based on a modified Hamilton filter. *JBES, 40*(1), 152–168. DOI 10.1080/07350015.2020.1784747. [Q1] — One-sided design phù hợp real-time/forecasting (no look-ahead). ✅ verified.
17. **Hodrick, R. J. (2020).** An exploration of trend-cycle decomposition methodologies in simulated data. NBER WP 26750. DOI 10.3386/w26750. — Hamilton filter thắng ở DGP đơn giản, HP/BK tốt hơn ở DGP phức tạp → Hamilton là lựa chọn defensible-but-not-universal. ✅ verified.
18. **Hodrick, R. J., & Prescott, E. C. (1997).** Postwar U.S. business cycles: An empirical investigation. *JMCB, 29*(1), 1–16. DOI 10.2307/2953682. [Q1] — HP filter gốc (phương pháp ta KHÔNG dùng và lý do). ✅ verified.
19. **Phillips, P. C. B., & Jin, S. (2021).** Business cycles, trend elimination, and the HP filter. *International Economic Review, 62*(2), 469–520. DOI 10.1111/iere.12494. [Q1] — Lý thuyết: HP không loại bỏ được stochastic trends kể cả asymptotically. (Companion "Boosting" DOI 10.1111/iere.12495 nếu cần cân bằng.) ✅ verified.

## F. Stationarity tests (RQ2)

20. **Dickey, D. A., & Fuller, W. A. (1979).** *JASA, 74*(366), 427–431. DOI 10.1080/01621459.1979.10482531. ✅
21. **Said, S. E., & Dickey, D. A. (1984).** Testing for unit roots in ARMA models of unknown order. *Biometrika, 71*(3), 599–607. DOI 10.1093/biomet/71.3.599. [ADF thực dụng] ✅
22. **Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992).** *Journal of Econometrics, 54*(1–3), 159–178. DOI 10.1016/0304-4076(92)90104-Y. [KPSS — null đảo ngược, lý do dùng kèm ADF] ✅
23. **Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996).** Efficient tests for an autoregressive unit root. *Econometrica, 64*(4), 813–836. DOI 10.2307/2171846. [DF-GLS — high power cho borderline I(0)/I(1)] ✅
24. **Phillips, P. C. B., & Perron, P. (1988).** *Biometrika, 75*(2), 335–346. DOI 10.1093/biomet/75.2.335. [PP — nonparametric correction] ✅

## G. Business-cycle band (RQ2)

25. **Baxter, M., & King, R. G. (1999).** Measuring business cycles: Approximate band-pass filters. *REStat, 81*(4), 575–593. DOI 10.1162/003465399558454. [Q1] — **Nguồn chuẩn cho dải 18–96 tháng** (6–32 quý, Burns–Mitchell convention). Burns & Mitchell (1946) cite qua đây hoặc như sách NBER. ✅ verified.
26. **Comin, D., & Gertler, M. (2006).** Medium-term business cycles. *AER, 96*(3), 523–551. DOI 10.1257/aer.96.3.523. [Top-5] — Biến động vĩ mô vượt ra ngoài dải hẹp → biện minh dải rộng 18–96 tháng. ✅ verified.
27. **Granger, C. W. J. (1966).** The typical spectral shape of an economic variable. *Econometrica, 34*(1), 150–161. DOI 10.2307/1909859. [Q1] — Spectra kinh tế tập trung ở low frequencies → dải nào mang tín hiệu khi augment. ✅ verified.

## H. ML inflation forecasting & FRED-MD (RQ3)

28. **McCracken, M. W., & Ng, S. (2016).** FRED-MD: A monthly database for macroeconomic research. *JBES, 34*(4), 574–589. DOI 10.1080/07350015.2015.1086655. [Q1 — dataset paper, tcode table] ✅
29. **Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., & Zilberman, E. (2021).** Forecasting inflation in a data-rich environment: The benefits of machine learning methods. *JBES, 39*(1), 98–119. DOI 10.1080/07350015.2019.1637745. [Q1] — RF beats benchmarks; template đánh giá. ✅
30. **Naghi, A. A., O'Neill, E., & Zaharieva, M. D. (2024).** The benefits of forecasting inflation with machine learning: New evidence. *Journal of Applied Econometrics, 39*(7), 1321–1331. DOI 10.1002/jae.3088. [Q1] — RF "disappointing" trong COVID/high-inflation 2020–22 → động lực cho augmentation + cẩn trọng với test window. ✅
31. **Goulet Coulombe, P., Leroux, M., Stevanovic, D., & Surprenant, S. (2022).** How is machine learning useful for macroeconomic forecasting? *Journal of Applied Econometrics, 37*(5), 920–964. DOI 10.1002/jae.2910. [Q1] — "Nonlinearity is the game changer"; K-fold CV best practice. ✅
32. **Goulet Coulombe, P. (2024).** The macroeconomy as a random forest. *Journal of Applied Econometrics, 39*(3), 401–421. DOI 10.1002/jae.3030. [Q1] — T≈600: structure/regularization > raw flexibility. ✅
33. **Paranhos, L. (2023).** Predicting inflation with recurrent neural networks. arXiv:2104.03757. [WP — flag status] — LSTM "competitive but not outstanding" trên short macro samples. ✅

## I. Classical benchmarks (RQ3)

34. **Atkeson, A., & Ohanian, L. E. (2001).** Are Phillips curves useful for forecasting inflation? *FRB Minneapolis Quarterly Review, 25*(1), 2–11. [No DOI — cite Fed URL] — Random-walk benchmark "floor". ✅
35. **Stock, J. H., & Watson, M. W. (1999).** Forecasting inflation. *Journal of Monetary Economics, 44*(2), 293–335. DOI 10.1016/S0304-3932(99)00027-6. ✅
36. **Stock, J. H., & Watson, M. W. (2007).** Why has U.S. inflation become harder to forecast? *JMCB, 39*(s1), 3–33. DOI 10.1111/j.1538-4616.2007.00014.x. [UC-SV benchmark] ✅

## J. Forecast evaluation (RQ3)

37. **Diebold, F. X., & Mariano, R. S. (1995).** Comparing predictive accuracy. *JBES, 13*(3), 253–263. DOI 10.1080/07350015.1995.10524599. ✅
38. **Harvey, D., Leybourne, S., & Newbold, P. (1997).** Testing the equality of prediction mean squared errors. *IJF, 13*(2), 281–291. DOI 10.1016/S0169-2070(96)00719-4. — **HLN small-sample correction — bắt buộc với 12 obs**. ✅
39. **Diebold, F. X. (2015).** Comparing predictive accuracy, twenty years later. *JBES, 33*(1), 1–9. DOI 10.1080/07350015.2014.983236. — DM so sánh forecasts, không phải models; pre-empt reviewer objection. ✅
40. **Tashman, L. J. (2000).** Out-of-sample tests of forecasting accuracy. *IJF, 16*(4), 437–450. DOI 10.1016/S0169-2070(00)00065-0. [Rolling-origin canonical] ✅
41. **Bergmeir, C., & Benítez, J. M. (2012).** On the use of cross-validation for time series predictor evaluation. *Information Sciences, 191*, 192–213. DOI 10.1016/j.ins.2011.12.028. ✅
42. **Theil, H. (1966).** *Applied economic forecasting*. North-Holland. [Sách, OCLC 170823 — chỉ rõ U2 trong text] ✅
43. **Hyndman, R. J., & Athanasopoulos, G. (2021).** *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/ ✅

## K. Tree extrapolation & M5 (RQ3 — modeling-space ablation)

44. **Januschowski, T., Wang, Y., Torkkola, K., Erkkilä, T., Hasson, H., & Gasthaus, J. (2022).** Forecasting with trees. *IJF, 38*(4), 1473–1481. DOI 10.1016/j.ijforecast.2021.10.004. [Q1] — **Trees không ngoại suy ra ngoài training range; cần detrending/differencing** — core citation cho trục modeling-space. ✅
45. **Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022).** M5 accuracy competition. *IJF, 38*(4), 1346–1364. DOI 10.1016/j.ijforecast.2021.11.013. ✅
46. **Hewamalage, H., Bergmeir, C., & Bandara, K. (2021).** Recurrent neural networks for time series forecasting. *IJF, 37*(1), 388–427. DOI 10.1016/j.ijforecast.2020.06.008. [Supporting] ✅

## L. Bootstrap & frequency-domain resampling (RQ-bridge)

47. **Künsch, H. R. (1989).** The jackknife and the bootstrap for general stationary observations. *Annals of Statistics, 17*(3), 1217–1241. DOI 10.1214/aos/1176347265. [MBB gốc] ✅
48. **Politis, D. N., & Romano, J. P. (1994).** The stationary bootstrap. *JASA, 89*(428), 1303–1313. DOI 10.1080/01621459.1994.10476870. ✅
49. **Bühlmann, P. (1997).** Sieve bootstrap for time series. *Bernoulli, 3*(2), 123–148. DOI 10.2307/3318584. ✅
50. **Franke, J., & Härdle, W. (1992).** On bootstrapping kernel spectral estimates. *Annals of Statistics, 20*(1), 121–145. DOI 10.1214/aos/1176348515. [FDB canonical] ✅
51. **Kirch, C., & Politis, D. N. (2011).** TFT-bootstrap: Resampling time series in the frequency domain to obtain replicates in the time domain. *Annals of Statistics, 39*(3), 1427–1470. DOI 10.1214/10-AOS868. — **Citation phương pháp quan trọng nhất: resample phase/magnitude của Fourier coefficients rồi IFFT — chính là scaffolding lý thuyết của augmentation operator của ta.** ✅

## M. Generative/synthetic data (RQ-bridge)

52. **Yoon, J., Jarrett, D., & van der Schaar, M. (2019).** Time-series generative adversarial networks (TimeGAN). *NeurIPS 32*. [A*] — Baseline deep-generative; cần nhiều data → làm sắc bén case cho lightweight spectral augmenter. ✅
53. **Takahashi, T., & Mizuno, T. (2025).** Generation of synthetic financial time series by diffusion models. *Quantitative Finance, 25*, 1507–1516. DOI 10.1080/14697688.2025.2528697. ✅
54. **Kim, H., Mok, J., Lee, D., Lew, J., Kim, S., & Yoon, S. (2025).** Causality-aware contrastive learning for robust multivariate time-series anomaly detection. *ICML 2025*. arXiv:2506.03964. [A*] — **Nguy hiểm nhất cho novelty: dichotomy causality-preserving/-disturbing đã tồn tại** (anomaly detection, causal-graph, không Fourier/band/macro). Bắt buộc cite + phân biệt. ✅
55. **Rygh, T., Vaage, C., Westgaard, S., & de Lange, P. E. (2025).** Inflation forecasting: LSTM networks vs. traditional models for accurate predictions. *Journal of Risk and Financial Management, 18*(7), 365. DOI 10.3390/jrfm18070365. — Same-task (inflation + augmentation bằng MBB time-domain) — baseline "cùng bài toán, khác công cụ". ✅ verified (MDPI + ResearchGate, tác giả xác nhận 6/6/2026).

## ⚠️ Cần xác minh thêm trước khi dùng (KHÔNG cite khi chưa verify)

- **Granger, C. W. J., & Hatanaka, M. (1964).** *Spectral Analysis of Economic Time Series*. Princeton UP — đề xuất làm nền cho claim "scalar phase shift bảo toàn cross-correlation"; chưa verify edition/ISBN.
- JRFM 18(7):365 (2025) — thiếu tên tác giả đầy đủ.
- arXiv:2404.16918 (online augmentation) — ứng viên chưa fetch abstract.

## Đã loại (không kiểm chứng được / không tồn tại độc lập)

- "FreqMask/FreqMix" như paper độc lập — là thành phần của FrAug (#3).
- Standalone "frequency warping augmentation" paper — không tồn tại; cite qua #1/#3/#5.
- Frequency Domain Bootstrap multivariate preprints (arXiv:1806.06523, 2102.01943) — chưa khóa venue/DOI.
- Levy & Dezhbakhsh follow-up Granger 1966 — venue ambiguous.
- Central-bank synthetic data (arXiv:2410.22519, BIS ifcb64_10) — grey literature only.
