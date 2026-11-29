## What this is

RetinaGate looks at one colour fundus photo and gives one of four answers:

| Answer | When |
|---|---|
| **Retake the photo** | The gradability model thinks the photo is too poor to grade |
| **Refer** | Calibrated probability of referable DR is above the refer threshold |
| **No referable retinopathy found** | Probability is below the clear threshold |
| **Uncertain: human grader** | Probability falls between the two thresholds |

*Referable* means moderate non-proliferative DR or worse (ICDR grade 2–4), the usual referral line in screening programmes.

## How it works

1. Crop the photo to the retinal disc, pad to a square, resize.
2. A frozen, ImageNet-pretrained image model turns the photo into a grid of feature vectors. It has never been trained on retinal images.
3. Two small logistic-regression heads read the averaged features. The *gate* ("ungradable") is trained on DDR (China). The *disease* head ("referable DR") is trained on DDR, APTOS 2019 and IDRiD (India); this is v2.
4. The referable score is calibrated (Platt scaling) on a held-out 20% validation split, and the three thresholds are set there. Everything was then frozen and committed **before** the test set (EyePACS, USA) was downloaded.

v1 was trained on DDR alone and learned a shortcut: in DDR's train and validation splits, one image series contains only healthy eyes. The full story is in the results tab.

## Who benefits

Nurses and medical assistants who take fundus photos in primary care, and people with diabetes who would otherwise wait for a specialist to read every photo. A tool like this could let graders spend their time on the uncertain and referable photos.

## Who could be harmed

- **A person with sight-threatening disease who is falsely cleared.** That is the worst error. The thresholds favour sensitivity, the missed rates are reported per 1,000 photos, and the results tab lists missed eyes by grade.
- **Eye clinics overloaded by false referrals.** Reported as unnecessary referrals per 1,000.
- **Populations and cameras it was never tested on.** Trained on Chinese and Indian photos; tested on US photos, where accuracy dropped to AUROC 0.80. It has **not** been tested on Malaysian patients, handheld or smartphone cameras, or children.
- **Anyone whose photo was compressed.** Re-saving a photo as JPEG at quality 70 changed a third of decisions in our robustness check. Upload the camera's original file.
- **People with other eye disease.** It only looks for diabetic retinopathy. A "no referable retinopathy" answer says nothing about glaucoma, macular oedema without retinopathy, or anything else.

## Limitations

- Research prototype. Not a medical device and not validated prospectively.
- Labels are single image-level grades from each dataset's own graders, with known label noise (especially APTOS).
- Accuracy on the untouched US test set (AUROC 0.797) is well below what a screening programme needs. At most, this could triage which photos a human grader sees first.
- DDR's official split is by image, not by patient, and its labels are confounded with image series in train and validation (see results).
- Only DDR has "ungradable" labels, so the retake gate is measured on DDR only.
- The heatmap shows what drove this model's score, not where the lesions are.

## Data and credits

- **DDR / OIA-DDR**: Li T. et al., *Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening*, Information Sciences 501 (2019). CC BY-NC-SA 4.0.
- **EyePACS** (Kaggle Diabetic Retinopathy Detection, 2015): California Healthcare Foundation / EyePACS, used under the competition's non-commercial research terms; test set only, no images redistributed.
- **APTOS 2019 Blindness Detection**: Asia Pacific Tele-Ophthalmology Society / Aravind Eye Hospital, Kaggle competition data, non-commercial research use.
- **IDRiD**: Porwal P. et al., *Indian Diabetic Retinopathy Image Dataset*, Data 3(3):25 (2018). CC BY 4.0.
- Pretrained backbones: [timm](https://github.com/huggingface/pytorch-image-models) and Meta's DINOv2 on Hugging Face.

Because the model heads were trained on DDR, the model weights are released under CC BY-NC-SA 4.0. The code is MIT.
