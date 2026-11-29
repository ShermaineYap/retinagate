## The short version

![AUROC on every evaluation set](figures/summary_auroc.png)

1. **v1** was trained on the DDR dataset (China), tuned and frozen on DDR validation (AUROC 0.973), then scored once on three held-out sets: DDR test 0.892, APTOS (India) 0.971, IDRiD (India) 0.945. The ranking mostly held, but the frozen thresholds did not. On DDR test it missed 85 referable eyes per 1,000; on the Indian sets it over-referred (about 50% specificity).
2. **Why validation lied:** in DDR's train and validation splits, every photo in one file-name series is grade 0 and every diseased photo is in the other series. A linear probe recognises the series from the same features with 88.7% accuracy, so the model could score well by recognising the series. ([details](SHORTCUT.md))
3. **v2** removes the single-class series and trains on DDR plus APTOS plus IDRiD. Its protocol was committed **before** a fourth dataset was downloaded: 2,999 EyePACS photos from the USA, one eye per patient.
4. **On that untouched set:** AUROC **0.797** (95% CI 0.776–0.819). The four-way policy auto-clears 402 per 1,000 photos and misses **21 referable eyes per 1,000** (a plain yes/no threshold misses 56). It sends 401 per 1,000 to a human grader. Of 126 severe or proliferative eyes, 4 were auto-cleared.

5. **Robustness (exploratory):** re-saving a photo as JPEG at quality 70 changes 33.5% of decisions, nearly all between a firm answer and *human grader* (0.2% jump straight between refer and clear). A 4-pixel shift changes 10%. Compression matters for deployment. ([details](ROBUSTNESS.md))

**Bottom line:** the abstain-and-retake design limits harm, but a frozen-feature model trained on Asian photos is not accurate enough on US photos to replace graders. It could at most triage. We report that rather than tune it away.

## v2 on EyePACS (untouched, per protocol)

| | v2 |
|---|---|
| AUROC | 0.797 (0.776–0.819) |
| Sensitivity / specificity at frozen threshold | 70.2% / 75.1% |
| Four-way: retake · human · auto-refer · auto-clear (per 1,000) | 75 · 401 · 121 · 402 |
| Four-way: missed referable / unnecessary referrals (per 1,000) | 21.0 / 48.7 |
| Local recalibration on 200 photos: sensitivity / specificity (median) | 89.5% / 44.7% |

Full tables: [v1 results](RESULTS.md) · [v2 results](RESULTS_V2.md) · [shortcut analysis](SHORTCUT.md) · [robustness](ROBUSTNESS.md) · [v2 protocol](../PROTOCOL_V2.md)
