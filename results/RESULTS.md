# RetinaGate evaluation results

Frozen model: backbone `convnext_tiny_384`, frozen at 2026-11-29T12:16:40.391398+00:00 on DDR validation only. Test sets scored afterwards, once.

Thresholds: gate P(ungradable) ≥ 0.003 → retake; P(referable) < 0.167 → no referral; ≥ 0.563 → refer; in between → human grader. Binary operating point 0.476.

## Referable DR, gradable images, single threshold (no abstention)

| Test set | n | Prevalence | AUROC (95% CI) | Sensitivity | Specificity | Missed / 1,000 | Unnecessary referrals / 1,000 | ECE |
|---|---|---|---|---|---|---|---|---|
| DDR test (China, held out) | 3759 | 45.0% | 0.892 (0.881–0.901) | 61.6% (59.3–63.9) | 93.5% (92.4–94.6) | 173 | 36 | 0.124 |
| APTOS 2019 (India, external) | 3662 | 40.6% | 0.971 (0.967–0.976) | 99.9% (99.8–100.0) | 54.9% (52.8–57.0) | 0 | 268 | 0.266 |
| IDRiD (India, external) | 516 | 62.6% | 0.945 (0.927–0.961) | 98.1% (96.6–99.4) | 47.7% (40.6–55.0) | 12 | 196 | 0.168 |

## Full four-way policy, per 1,000 photos screened

| Test set | Retake | Human grader | Auto-refer | Auto-clear | Missed referable (auto-cleared) | Unnecessary auto-referrals | Sensitivity on auto-decided | Specificity on auto-decided |
|---|---|---|---|---|---|---|---|---|
| DDR test (China, held out) | 145 | 145 | 208 | 502 | 84.8 | 24.8 | 68.3% | 94.4% |
| APTOS 2019 (India, external) | 16 | 183 | 628 | 173 | 0.0 | 228.3 | 100.0% | 43.1% |
| IDRiD (India, external) | 6 | 89 | 793 | 112 | 0.0 | 184.1 | 100.0% | 37.9% |

## Gradability gate (DDR test, the only set with ungradable labels)

AUROC 0.995 (0.993–0.996); flags 99.4% of ungradable photos for retake and 6.7% of gradable photos (false retakes).
External sets have no ungradable labels; the gate flagged 1.6% of APTOS and 0.6% of IDRiD photos.

## Missed referable eyes by grade (auto-cleared)

| Test set | Moderate (2) | Severe (3) | Proliferative (4) |
|---|---|---|---|
| DDR test (China, held out) | 347 | 0 | 1 |
| APTOS 2019 (India, external) | 0 | 0 | 0 |
| IDRiD (India, external) | 0 | 0 | 0 |

## Backbone ablation (AUROC, referable DR, gradable images)

Selection used the validation column only.

| Features | DDR validation | DDR test | APTOS | IDRiD |
|---|---|---|---|---|
| `effb0_448` | 0.971 | 0.877 (0.866–0.887) | 0.960 (0.955–0.966) | 0.947 (0.929–0.963) |
| `convnext_tiny_384` | 0.973 | 0.892 (0.881–0.901) | 0.971 (0.967–0.976) | 0.945 (0.927–0.961) |
| `dinov2s_224` | 0.966 | 0.873 (0.861–0.883) | 0.962 (0.957–0.968) | 0.938 (0.918–0.955) |
| `handcrafted` | 0.832 | 0.718 (0.702–0.734) | 0.688 (0.672–0.705) | 0.768 (0.724–0.808) |

MLP head instead of logistic regression (validation AUROC, 3 seeds): 0.968 ± 0.000.

Bootstrap 95% CIs from 2,000 resamples (seed 0). Figures: `results/figures/evaluation.png`.
