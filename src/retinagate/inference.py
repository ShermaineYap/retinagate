"""Single-image inference used by the demo app and the CLI.

    python -m retinagate.inference path/to/fundus.jpg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .backbones import SPECS, Backbone
from .model import ScreeningModel
from .policy import Thresholds, decide
from .preprocess import standardize

ROOT = Path(__file__).resolve().parents[2]


class Screener:
    def __init__(self, model_path: str | Path = ROOT / "models" / "retinagate.json"):
        self.model = ScreeningModel.load(model_path)
        self.backbone = Backbone(SPECS[self.model.backbone])

    def __call__(self, img: Image.Image) -> dict:
        pre = standardize(img)
        x = self.backbone.to_tensor([pre])
        device = next(self.backbone.parameters()).device
        tokens = self.backbone.tokens(x.to(device))[0].float().cpu().numpy().astype(np.float64)  # (N,D)
        feat = tokens.mean(0, keepdims=True)
        m = self.model
        p_ung = float(m.p_ungradable(feat)[0])
        p_ref = float(m.p_referable(feat)[0])
        decision = str(decide(np.array([p_ung]), np.array([p_ref]), m.thresholds)[0])
        scores = m.disease.token_scores(tokens)                          # (N,)
        side = int(round(np.sqrt(len(scores))))
        return dict(decision=decision, p_ungradable=p_ung, p_referable=p_ref,
                    contribution_map=scores.reshape(side, side), preprocessed=pre,
                    thresholds=m.thresholds.__dict__)


def overlay(pre: Image.Image, cmap_grid: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Red = region pushes towards 'refer', blue = pushes away. Symmetric scale."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import cm
    g = cmap_grid - np.median(cmap_grid)
    lim = np.abs(g).max() or 1.0
    norm = (g / lim + 1) / 2
    heat = Image.fromarray((cm.RdBu_r(norm)[..., :3] * 255).astype(np.uint8))
    heat = heat.resize(pre.size, Image.BICUBIC)
    mask = np.asarray(pre.convert("L")) > 10
    blended = Image.blend(pre.convert("RGB"), heat, alpha)
    out = np.where(mask[..., None], np.asarray(blended), np.asarray(pre.convert("RGB")))
    return Image.fromarray(out.astype(np.uint8))


if __name__ == "__main__":
    s = Screener()
    for p in sys.argv[1:]:
        r = s(Image.open(p))
        print(json.dumps({k: r[k] for k in ["decision", "p_ungradable", "p_referable"]}), p)
