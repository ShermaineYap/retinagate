# Protocol for RetinaGate v2 (written and committed before any v2 test data was downloaded)

## Why there is a v2

v1 was frozen on DDR validation and then scored once on DDR test, APTOS and IDRiD (`results/RESULTS.md`, commit "Freeze model and thresholds…"). Its referable-DR ranking held up (AUROC 0.89–0.97) but its thresholds did not transfer, and DDR validation (AUROC 0.973) badly overstated DDR test (0.892).

Post-hoc analysis (`scripts/analyze_shortcut.py`, `results/SHORTCUT.md`) found why. DDR images come in two file-name series. In DDR **train and validation, every timestamp-named image is grade 0**, and all diseased images belong to the other ("007-") series. A model can therefore score well on validation by recognising the series rather than the disease. In DDR test, the timestamped series does contain disease (34% referable), and v1's sensitivity on it fell to 41%.

v1's results stay in the repo unchanged as the primary, pre-registered result. v2 is a correction designed **after** seeing v1's test results, so DDR test, APTOS and IDRiD can no longer serve as unbiased tests for it. v2 is therefore judged on a fourth dataset that has not been downloaded or looked at.

## v2 model (disease head only; the v1 gate is reused unchanged)

- Backbone: `convnext_tiny_384`, the v1 choice. Not re-selected.
- Development pool (gradable images only):
  - DDR "007-" series, all official splits;
  - DDR timestamped images from the **test** split (both classes present);
  - all of APTOS 2019 and IDRiD.
  - **Excluded:** DDR timestamped images from train and validation. They are all grade 0, so they can only teach "this series means healthy".
- Split: stratified random 80% train / 20% validation by (source, referable), seed 0. Sources: `ddr007`, `ddr_ts`, `aptos`, `idrid`.
- Head: logistic regression; C from the v1 grid, chosen by pooled validation AUROC.
- Calibration: Platt scaling on pooled validation.
- Thresholds: the same targets as v1 (`configs/policy.json`): clear below 97% sensitivity, refer above 95% specificity, binary point at 90% sensitivity, all on pooled validation.

## v2 test set (untouched until v2 is frozen and committed)

- EyePACS, Kaggle Diabetic Retinopathy Detection 2015 labelled set (USA), from the `ctmedtech/EYEPACS` mirror.
- One eye per patient, chosen at random; 3,000 patients drawn at random with seed 0. The draw uses only patient IDs, never labels or pixels.
- Same preprocessing; same metrics and bootstrap as v1.

## Endpoints (fixed now)

1. AUROC for referable DR (grade 2–4) on EyePACS, with 95% CI.
2. Sensitivity, specificity, missed and unnecessary referrals per 1,000 at the frozen v2 binary threshold.
3. Four-way policy outcomes per 1,000 (gate + band).
4. **Local recalibration** (simulates a clinic grading a small local sample before go-live): draw 200 EyePACS images at random, refit Platt scaling and the three thresholds on them with the same targets, and score the other 2,800. Repeat 200 times (seeds 0–199). Report the median and 2.5–97.5 percentiles of sensitivity, specificity, missed per 1,000, unnecessary referrals per 1,000 and the human-grader rate.

Any analysis not listed here will be labelled exploratory.
