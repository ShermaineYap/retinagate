<p align="center"><img src="brand/logo_wordmark.png" width="560" alt="RetinaGate"></p>

# RetinaGate

**Referable diabetic-retinopathy screening that says "retake" or "ask a human" instead of guessing.**

One colour fundus photo in, one of four answers out: **Refer**, **No referable retinopathy**, **Retake the photo**, or **Uncertain: send to a human grader**. Every answer comes with the error rate measured for it on data the model never saw.

> Research prototype for the *AI for Medicine* student hackathon (Devpost, 2026). **Not a medical device.** Do not use for clinical decisions.

- Live demo: {{DEMO_URL}}
- Video: {{VIDEO_URL}}
- Full results: [`results/RESULTS.md`](results/RESULTS.md)

## Why

Diabetic retinopathy is silent until it is advanced, and grader time is the bottleneck in screening programmes. In Malaysia, 15.6% of adults have diabetes (NHMS 2023), and in one Kuala Lumpur study 29.2% of people with type 2 diabetes already had retinopathy at their first eye examination. Many published models report excellent accuracy on their own dataset and then drop on another country's photos. RetinaGate is built around measuring that drop and refusing to answer where it is unreliable.

## Headline results

{{HEADLINE}}

## How it works

```
photo ─► crop to retinal disc, pad, resize ─► frozen ImageNet backbone ─► grid of feature vectors
                                                                             │ mean
                                          ┌──────────────────────────────────┴──────────────┐
                                  gate head (logistic)                          disease head (logistic)
                                  P(ungradable)                                 Platt-calibrated P(referable DR)
                                          └──────────────► four-way decision ◄──────────────┘
```

1. **Preprocess** (`src/retinagate/preprocess.py`): crop the black border, pad to square, resize to 448 px. The same function runs on every dataset and on uploads.
2. **Features** (`src/retinagate/backbones.py`): a frozen backbone pretrained on ImageNet only (no retinal images), so no evaluation image can have leaked into pretraining. Candidates: EfficientNet-B0 at 448 px, ConvNeXt-Tiny at 384 px, DINOv2-small at 224 px, plus a non-deep baseline of 45 handcrafted colour, contrast and sharpness statistics.
3. **Heads** (`src/retinagate/model.py`): two L2-regularised logistic regressions on standardised mean-pooled features, trained on the DDR training split. The *gate* learns DDR's "ungradable" label; the *disease* head learns referable DR (ICDR grade 2–4 vs 0–1) on gradable photos.
4. **Selection, calibration, thresholds** (`scripts/select_and_freeze.py`): backbone and regularisation strength are chosen by AUROC on **DDR validation only**. The disease score is Platt-calibrated on the same validation split. Thresholds come from targets fixed in [`configs/policy.json`](configs/policy.json) before any data was seen:
   - retake if P(ungradable) is above the level that keeps 95% of gradable validation photos;
   - clear ("no referable retinopathy") below the threshold that keeps 97% validation sensitivity;
   - refer above the threshold that gives 95% validation specificity;
   - otherwise, human grader.

   Everything is then written to `models/retinagate.json` (plain JSON, no pickles) and frozen.
5. **Evaluation** (`scripts/evaluate.py`): the frozen model is scored once on three test sets.
6. **Explanation** (`src/retinagate/inference.py`): because the image feature is a mean over regions and the head is linear, the logit is exactly the average of one score per region plus a constant. The heatmap colours each region by its own score. It is an exact decomposition of this model's score, not a lesion detector.

## Evaluation protocol

| Set | Source | Role | Photos |
|---|---|---|---|
| DDR train | China, 147 hospitals | fit heads | 6,835 |
| DDR valid | China | choose backbone and C, calibrate, set thresholds | 2,733 |
| DDR test | China | held-out test (same source) | 4,105 |
| APTOS 2019 | India (Aravind) | **external** test, never used before freezing | 3,662 |
| IDRiD | India (Nanded) | **external** test, never used before freezing | 516 |

Metrics: AUROC; sensitivity, specificity, PPV and NPV at the frozen binary point; **missed referable eyes and unnecessary referrals per 1,000 photos**; expected calibration error; and the full four-way policy outcome per 1,000 photos. All with percentile-bootstrap 95% CIs (2,000 resamples, seed 0). The logistic heads are deterministic; seed sensitivity was checked with an MLP head over three seeds on validation (no gain, so the simpler head was kept).

## Reproduce

CPU only. Tested on 2 cores / 7 GB RAM, about 2 hours end to end.

```bash
pip install -r requirements.txt        # exact versions: requirements-lock.txt
make data       # downloads DDR, APTOS, IDRiD from public mirrors, preprocesses (~15 min, 600 MB)
make features   # frozen features for every image and backbone (~1.5 h)
make select     # validation-only selection, calibration, thresholds -> models/retinagate.json
make eval       # scores the frozen model -> results/RESULTS.md, results/metrics.json, figures
make test       # unit tests
make app        # Gradio demo at http://localhost:7860
```

Screen a single photo from the command line:

```bash
python -m retinagate.inference path/to/photo.jpg      # run from src/ or with PYTHONPATH=src
```

Configuration lives in `configs/policy.json`. The frozen model, `results/selection.json` (validation scores for every candidate) and `results/metrics.json` are committed so the numbers can be checked without rerunning.

## Who benefits, and who could be harmed

See [`app_assets/about.md`](app_assets/about.md); it is the same text shown in the app.

## Limitations

- Not prospectively validated; not tested on Malaysian patients, handheld or smartphone fundus cameras, or children.
- Image-level labels from each dataset's own graders, with known noise (especially APTOS).
- DDR's official split is by image, not by patient, so the DDR test number may be optimistic. The external sets are the real test.
- The gate can only be measured on DDR, the only dataset with ungradable labels.
- Frozen features plus a linear head trade some accuracy for speed, reproducibility on a laptop CPU, and an exact explanation. Fine-tuning is the obvious next step.

## Data, models and code credits

- **DDR (OIA-DDR)**: Li T., Gao Y., Wang K., Guo S., Liu H., Kang H. *Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening.* Information Sciences 501:511–522 (2019). CC BY-NC-SA 4.0. Mirror: `ctmedtech/DDR-dataset` on Hugging Face.
- **APTOS 2019 Blindness Detection**: Asia Pacific Tele-Ophthalmology Society, Kaggle (2019). Competition data for non-commercial research. Mirror: `Tejaswini628/aptos-fundus-images` on Hugging Face.
- **IDRiD**: Porwal P. et al. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* Data 3(3):25 (2018). CC BY 4.0. Mirror: `amin-nejad/idrid-disease-grading` on Hugging Face.
- **Backbones**: EfficientNet-B0 and ConvNeXt-Tiny weights from [timm](https://github.com/huggingface/pytorch-image-models) (Apache 2.0); DINOv2-small (`facebook/dinov2-small`, Apache 2.0).
- **Libraries**: PyTorch, timm, Hugging Face Transformers, scikit-learn, OpenCV, Gradio, matplotlib.
- **Malaysian context**: NHMS 2023 fact sheet (Institute for Public Health, MOH Malaysia); study of awareness and retinopathy at the first eye-clinic visit among type 2 diabetic patients at a Kuala Lumpur tertiary centre ([PMC3340716](https://pmc.ncbi.nlm.nih.gov/articles/PMC3340716)).
- Demo example photos are from IDRiD (CC BY 4.0) and DDR (CC BY-NC-SA 4.0), preprocessed.

**AI tools disclosure:** Claude (Anthropic) was used to help write code, documentation and the video script; all code was reviewed, run and is explained by the author, and every number comes from the scripts in this repo.

## Licence

Code: MIT (see `LICENSE`). Trained model file `models/retinagate.json`: CC BY-NC-SA 4.0, because it is derived from DDR.
