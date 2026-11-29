# RetinaGate v2 on EyePACS (USA): the untouched test set

Protocol: `PROTOCOL_V2.md`, committed before EyePACS was downloaded. 2,999 photos, one eye per patient, referable prevalence 18.9%. Grades: {0: 2207, 1: 225, 2: 441, 3: 60, 4: 66}.

## Endpoints 1–2: ranking and frozen binary threshold

| Model | AUROC (95% CI) | Sensitivity | Specificity | Missed / 1,000 | Unnecessary referrals / 1,000 | ECE |
|---|---|---|---|---|---|---|
| **v2** (protocol) | 0.797 (0.776–0.819) | 70.2% (66.3–74.0) | 75.1% (73.4–76.8) | 56 | 202 | 0.152 |
| v1 (extra comparison) | 0.776 (0.754–0.797) | 73.4% (69.5–76.9) | 66.4% (64.5–68.3) | 50 | 272 | 0.237 |

## Endpoint 3: four-way policy, per 1,000 photos

| Model | Retake | Human grader | Auto-refer | Auto-clear | Missed (auto-cleared) | Unnecessary auto-referrals |
|---|---|---|---|---|---|---|
| v2 | 75 | 401 | 121 | 402 | 21.0 | 48.7 |
| v1 | 75 | 244 | 320 | 360 | 19.0 | 203.7 |

## Endpoint 4: local recalibration on 200 photos (200 random draws)

Median (2.5–97.5 percentile across draws), scored on the remaining photos.

| Measure | After local recalibration |
|---|---|
| Sensitivity (binary) | 89.5% (74.7–97.2) |
| Specificity (binary) | 44.7% (19.2–68.8) |
| Missed / 1,000 (binary) | 20.0 (5.4–47.5) |
| Unnecessary referrals / 1,000 (binary) | 447.8 (253.9–654.9) |
| Four-way: missed / 1,000 | 6.8 (0.4–25.0) |
| Four-way: unnecessary auto-referrals / 1,000 | 34.5 (16.1–62.9) |
| Four-way: human grader / 1,000 | 669.3 (398.2–792.5) |
| Four-way: retake / 1,000 | 75.4 (72.9–77.5) |

## Exploratory (not pre-specified)

**What happened to each grade under the v2 four-way policy (EyePACS):**

| Grade | n | Auto-refer | Human grader | Retake | Auto-cleared |
|---|---|---|---|---|---|
| 0 | 2207 | 125 | 872 | 162 | 1048 |
| 1 | 225 | 21 | 102 | 8 | 94 |
| 2 | 441 | 131 | 210 | 41 | 59 |
| 3 | 60 | 43 | 12 | 3 | 2 |
| 4 | 66 | 44 | 8 | 12 | 2 |

Sight-threatening eyes (grade 3–4, n=126): 4 auto-cleared.

AUROC on photos the gate passed: 0.804 (n=2773); on photos it flagged for retake: 0.703 (n=226).
