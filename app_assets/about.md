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
3. Two small logistic-regression heads, trained on the DDR dataset (China), read the averaged features: one for "ungradable", one for "referable DR".
4. The referable score is calibrated (Platt scaling) on DDR validation data. The three thresholds are set on that same validation data, then frozen before any test set is scored.

## Who benefits

Nurses and medical assistants who take fundus photos in primary care, and people with diabetes who would otherwise wait for a specialist to read every photo. A tool like this could let graders spend their time on the uncertain and referable photos.

## Who could be harmed

- **A person with sight-threatening disease who is falsely cleared.** That is the worst error. The thresholds favour sensitivity, the missed rates are reported per 1,000 photos, and the results tab lists missed eyes by grade.
- **Eye clinics overloaded by false referrals.** Reported as unnecessary referrals per 1,000.
- **Populations and cameras it was never tested on.** It was trained in China and tested in India. It has **not** been tested on Malaysian patients, handheld or smartphone cameras, or children.
- **People with other eye disease.** It only looks for diabetic retinopathy. A "no referable retinopathy" answer says nothing about glaucoma, macular oedema without retinopathy, or anything else.

## Limitations

- Research prototype. Not a medical device and not validated prospectively.
- Labels are single image-level grades from each dataset's own graders, with known label noise (especially APTOS).
- DDR's official split is by image, not by patient. A person's two eyes may fall on different sides of the split, so the DDR test result may be optimistic. The two external Indian sets do not have this problem.
- Only DDR has "ungradable" labels, so the retake gate is measured on DDR only.
- The heatmap shows what drove this model's score, not where the lesions are.

## Data and credits

- **DDR / OIA-DDR**: Li T. et al., *Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening*, Information Sciences 501 (2019). CC BY-NC-SA 4.0.
- **APTOS 2019 Blindness Detection**: Asia Pacific Tele-Ophthalmology Society / Aravind Eye Hospital, Kaggle competition data, non-commercial research use.
- **IDRiD**: Porwal P. et al., *Indian Diabetic Retinopathy Image Dataset*, Data 3(3):25 (2018). CC BY 4.0.
- Pretrained backbones: [timm](https://github.com/huggingface/pytorch-image-models) and Meta's DINOv2 on Hugging Face.

Because the model heads were trained on DDR, the model weights are released under CC BY-NC-SA 4.0. The code is MIT.
