<p align="center"><img src="brand/logo_wordmark.png" width="560" alt="RetinaGate"></p>

# RetinaGate

**Referable diabetic-retinopathy screening that says "retake" or "ask a human" instead of guessing, plus an evaluation that caught its own shortcut.**

One colour fundus photo in, one of four answers out: **Refer**, **No referable retinopathy**, **Retake the photo**, or **Uncertain: send to a human grader**. Each answer shows how often it was right on a test set the model never saw.

> Research prototype for the *AI for Medicine* student hackathon (Devpost, 2026). **Not a medical device.** Do not use for clinical decisions.

- Live demo: https://huggingface.co/spaces/Shermaine526/retinagate
- Video (2:18): https://youtu.be/Ca_lPgUgCBU
- One-page results: [`results/SUMMARY.md`](results/SUMMARY.md)

## Why

Diabetic retinopathy is silent until it is advanced, and grader time is the bottleneck in screening. In Malaysia, 15.6% of adults have diabetes (NHMS 2023), and in one Kuala Lumpur study 29.2% of people with type 2 diabetes already had retinopathy at their first eye examination. Published models often report excellent accuracy on their own dataset and then drop on another country's photos. RetinaGate is built to measure that drop honestly and to refuse to answer where it is unreliable.

## Results

<p align="center"><img src="results/figures/summary_auroc.png" width="760" alt="AUROC on every evaluation set"></p>

| | What happened |
|---|---|
| **v1** (trained on DDR, China) | Frozen on DDR validation (AUROC 0.973), then scored once: DDR test **0.892**, APTOS (India) **0.971**, IDRiD (India) **0.945**. The ranking held up, but the frozen thresholds didn't transfer: 85 referable eyes per 1,000 missed on DDR test, about 50% specificity on the Indian sets. ([full v1 results](results/RESULTS.md)) |
| **Why validation lied** | In DDR's train and validation splits, every timestamp-named photo is grade 0; all disease is in the other file series. The model could score well by recognising the series. Within-series validation AUROC was only 0.833. ([shortcut analysis](results/SHORTCUT.md)) |
| **v2** (shortcut removed; DDR + APTOS + IDRiD) | Protocol committed **before** downloading a fourth dataset ([`PROTOCOL_V2.md`](PROTOCOL_V2.md)). On **2,999 untouched EyePACS photos (USA)**: AUROC **0.797** (0.776–0.819). The four-way policy misses **21 referable eyes per 1,000** (a plain threshold misses 56), auto-clears 40% of photos and sends 40% to a human. Of 126 severe or proliferative eyes, 4 were auto-cleared. ([full v2 results](results/RESULTS_V2.md)) |
| **Robustness** (exploratory) | Re-saving a photo as JPEG at quality 70 changes 33.5% of decisions, almost all between a firm answer and *human grader* (0.2% straight between refer and clear). ([robustness](results/ROBUSTNESS.md)) |

**Bottom line:** the retake-and-abstain design limits harm, but frozen ImageNet features plus a linear head, trained on Asian photos, are not accurate enough on US photos to replace graders. We report that rather than tune it away.

## How it works

```
photo ─► crop to retinal disc, square, 448 px, JPEG q93 ─► frozen ConvNeXt-Tiny (ImageNet) ─► 12×12 grid of features
                                                                                │ mean
                                     ┌──────────────────────────────────────────┴───────────────┐
                           gate head (logistic)                                  disease head (logistic)
                           P(ungradable)                                         Platt-calibrated P(referable DR)
                                     └────────────────► four-way decision ◄──────────────────────┘
```

1. **Preprocess** (`src/retinagate/preprocess.py`): crop the black border, pad to square, resize to 448 px, then JPEG at quality 93. Inference repeats the JPEG step exactly, because the model is sensitive to it.
2. **Features** (`src/retinagate/backbones.py`): a frozen backbone pretrained on ImageNet only, so no retinal image can have leaked into pretraining. Candidates were EfficientNet-B0 (448 px), ConvNeXt-Tiny (384 px), DINOv2-small (224 px), and a non-deep baseline of 45 handcrafted colour, contrast and sharpness statistics. ConvNeXt-Tiny won on validation.
3. **Heads** (`src/retinagate/model.py`): L2-regularised logistic regressions on standardised, mean-pooled features. *Gate*: DDR's "ungradable" label. *Disease*: referable DR (ICDR grade 2–4 vs 0–1).
4. **Selection, calibration and thresholds** happen on validation data only, using targets fixed in advance in [`configs/policy.json`](configs/policy.json):
   - retake if P(ungradable) is above the level that keeps 95% of gradable photos;
   - clear below the threshold that keeps 97% sensitivity;
   - refer above the threshold that gives 95% specificity;
   - otherwise, human grader.

   The model is stored as plain JSON (`models/*.json`, no pickles).
5. **Explanation** (`src/retinagate/inference.py`): the image feature is a mean over regions and the head is linear, so the logit is exactly the average of one score per region plus a constant. The heatmap colours each region by its own score. It shows what drove this model, not where lesions are.

## What was frozen when (git history)

1. `Freeze model and thresholds (selected on DDR validation only)`: v1 frozen before any test set was scored.
2. `v1 test results, post-hoc shortcut analysis, and v2 protocol`: v2 protocol written before any v2 test data.
3. `Freeze v2 per PROTOCOL_V2.md (before downloading the EyePACS test set)`.
4. EyePACS downloaded and scored once.
5. A clean-clone reproduction check then found that re-running `make v2` *after* EyePACS was on disk would have pulled EyePACS into v2's training pool. The committed v2 was trained before EyePACS existed and is unaffected; the script now excludes EyePACS explicitly, and a clean clone reproduces every committed model and table exactly.

## Evaluation data

| Set | Source | Used for | Photos |
|---|---|---|---|
| DDR train / valid / test | China, 147 hospitals | v1: train / select / test. v2: development pool | 6,835 / 2,733 / 4,105 |
| APTOS 2019 | India (Aravind) | v1: external test. v2: development pool | 3,662 |
| IDRiD | India (Nanded) | v1: external test. v2: development pool | 516 |
| **EyePACS** | **USA** | **v2 (and v1) untouched test**, one eye per patient | **2,999** |

Metrics: AUROC; sensitivity, specificity, PPV and NPV; **missed referable eyes and unnecessary referrals per 1,000 photos**; expected calibration error; four-way policy outcomes per 1,000; percentile-bootstrap 95% CIs (2,000 resamples, seed 0). The logistic heads are deterministic. Seed sensitivity was checked with an MLP head over three seeds (validation AUROC 0.968 ± 0.000), which gave no gain, so the simpler head was kept.

## Reproduce

CPU only; tested on 2 cores and 7 GB RAM; about 2.5 hours end to end.

```bash
pip install -r requirements.txt        # exact versions: requirements-lock.txt
make data       # DDR, APTOS, IDRiD from public Hugging Face mirrors (~15 min, 600 MB)
make features   # frozen features, all backbones (~1.5 h)
make select     # v1: validation-only selection, calibration, thresholds
make eval       # v1: score DDR test, APTOS, IDRiD -> results/RESULTS.md
make shortcut   # post-hoc shortcut analysis -> results/SHORTCUT.md
make v2         # train and freeze v2 per PROTOCOL_V2.md
make eyepacs    # draw and preprocess the EyePACS test sample, extract features (~25 min)
make eval-v2    # score v2 and v1 on EyePACS -> results/RESULTS_V2.md
make robustness # exploratory test-retest check -> results/ROBUSTNESS.md
make test       # unit tests
make app        # Gradio demo at http://localhost:7860
```

Screen one photo from the command line: `PYTHONPATH=src python -m retinagate.inference photo.jpg`

All frozen models, `results/*.json` and the tables are committed, so the numbers can be checked without rerunning.

## Who benefits, who could be harmed, and limitations

See [`app_assets/about.md`](app_assets/about.md); the app shows the same text. In short:

- A falsely cleared eye is the worst error, so misses are reported per 1,000 and by grade.
- It has not been tested on Malaysian patients, handheld or smartphone cameras, or children.
- It is sensitive to JPEG compression.
- Labels are single image-level grades with known noise.

## Data, models and code credits

- **DDR (OIA-DDR)**: Li T., Gao Y., Wang K., Guo S., Liu H., Kang H. *Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening.* Information Sciences 501:511–522 (2019). CC BY-NC-SA 4.0. Mirror: `ctmedtech/DDR-dataset`.
- **APTOS 2019 Blindness Detection**: Asia Pacific Tele-Ophthalmology Society, Kaggle (2019); non-commercial research use. Mirror: `Tejaswini628/aptos-fundus-images`.
- **IDRiD**: Porwal P. et al. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* Data 3(3):25 (2018). CC BY 4.0. Mirror: `amin-nejad/idrid-disease-grading`.
- **EyePACS**: Kaggle Diabetic Retinopathy Detection (2015), EyePACS; non-commercial research use. Mirror: `ctmedtech/EYEPACS`. Test only; no images redistributed.
- **Backbones**: ConvNeXt-Tiny and EfficientNet-B0 via [timm](https://github.com/huggingface/pytorch-image-models) (Apache 2.0); DINOv2-small (`facebook/dinov2-small`, Apache 2.0).
- **Libraries**: PyTorch, timm, Hugging Face Transformers and Hub, scikit-learn, OpenCV, Gradio, matplotlib, Playwright and Piper (video).
- **Malaysian context**: NHMS 2023 fact sheet (Institute for Public Health, MOH Malaysia); study of awareness and retinopathy at first eye-clinic visit, Kuala Lumpur ([PMC3340716](https://pmc.ncbi.nlm.nih.gov/articles/PMC3340716)).
- Demo examples: original photos from IDRiD (CC BY 4.0) and DDR (CC BY-NC-SA 4.0); see `app_assets/examples/ATTRIBUTION.md`.

**AI tools disclosure:** Claude (Anthropic) helped write code, documentation and the video script. The author reviewed and ran all code and can explain it; every number comes from the scripts in this repo.

## Licence

Code: MIT (`LICENSE`). Model files in `models/`: CC BY-NC-SA 4.0, because they are derived from DDR.
