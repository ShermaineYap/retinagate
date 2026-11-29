"""Exploratory test-retest robustness of v2 (not in PROTOCOL_V2.md).

400 random photos from the v2 validation split (seed 0). Each is perturbed the
way a re-take or re-upload might differ, and we measure how much P(referable)
moves and how often the four-way decision changes.

Usage: python scripts/robustness.py -> results/ROBUSTNESS.md
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from retinagate import data  # noqa: E402
from retinagate.backbones import SPECS, Backbone  # noqa: E402
from retinagate.model import ScreeningModel  # noqa: E402
from retinagate.policy import decide  # noqa: E402
from train_v2 import source  # noqa: E402


def shift(img, dx, dy):
    out = Image.new("RGB", img.size)
    out.paste(img, (dx, dy))
    return out


def jpeg(img, q):
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


PERTURB = {
    "shift 4 px": lambda im: shift(im, 4, 4),
    "JPEG quality 70": lambda im: jpeg(im, 70),
    "brightness +8%": lambda im: ImageEnhance.Brightness(im).enhance(1.08),
    "zoom 3%": lambda im: im.resize((int(im.width * 1.03),) * 2, Image.BICUBIC).crop(
        (int(im.width * 0.015),) * 2 + (int(im.width * 0.015) + im.width,) * 2),
}


def main():
    m = ScreeningModel.load(ROOT / "models" / "retinagate_v2.json")
    df, X = data.load(ROOT / "features", m.backbone, ROOT / "data" / "manifest.csv")
    df["source"] = source(df)
    keep = (df.grade != 5) & ~((df.source == "ddr_ts") & df.split.isin(["train", "valid"])) \
        & (df.dataset != "eyepacs")
    d = df[keep.values].reset_index(drop=True)
    Xk = X[keep.values]
    _, iva = train_test_split(np.arange(len(d)), test_size=0.2, random_state=0,
                              stratify=d.source + "_" + d.referable.astype(str))
    pick = np.random.default_rng(0).choice(iva, 400, replace=False)
    bb = Backbone(SPECS[m.backbone])
    p0 = m.p_referable(Xk[pick])
    pg0 = m.p_ungradable(Xk[pick])
    dec0 = decide(pg0, p0, m.thresholds)
    L = ["# Test-retest robustness (exploratory)", "",
         "400 held-out validation photos, each perturbed once. Four-way decisions compared "
         "with the unperturbed photo.", "",
         "| Perturbation | Median abs. change in P(referable) | 90th percentile | "
         "Decision changed | Changed between refer and clear |", "|---|---|---|---|---|"]
    for name, fn in PERTURB.items():
        feats = []
        for i in range(0, len(pick), 16):
            imgs = [fn(Image.open(ROOT / d.path[j]).convert("RGB")) for j in pick[i:i + 16]]
            feats.append(bb.embed(imgs))
        F = np.concatenate(feats).astype(np.float64)
        p1 = m.p_referable(F)
        dec1 = decide(m.p_ungradable(F), p1, m.thresholds)
        dp = np.abs(p1 - p0)
        flip = (dec1 != dec0).mean()
        hard = (((dec0 == "refer") & (dec1 == "no_refer")) | ((dec0 == "no_refer") & (dec1 == "refer"))).mean()
        L.append(f"| {name} | {np.median(dp):.3f} | {np.quantile(dp, 0.9):.3f} | "
                 f"{100*flip:.1f}% | {100*hard:.1f}% |")
        print(L[-1], flush=True)
    L += ["", "Most changes move a photo between a firm answer and *human grader*, which is "
          "what the abstention band is for. Changes straight from refer to clear are the "
          "ones that matter most."]
    (ROOT / "results" / "ROBUSTNESS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
