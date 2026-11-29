"""Post-hoc analysis of v1 (exploratory; run after v1 test scores were seen).

Shows that in DDR the DR label is confounded with the image series, which
explains why DDR validation overstated DDR test performance.

Usage: python scripts/analyze_shortcut.py   -> results/SHORTCUT.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retinagate import data  # noqa: E402
from retinagate.model import ScreeningModel  # noqa: E402


def series(df):
    s = np.where(df.image_id.str.match(r"^\d{3}-"), "ddr007", "ddr_ts")
    return np.where(df.dataset == "ddr", s, df.dataset)


def main():
    M = ScreeningModel.load(ROOT / "models" / "retinagate.json")
    df, X = data.load(ROOT / "features", M.backbone, ROOT / "data" / "manifest.csv")
    orig = df.dataset.isin(["ddr", "aptos", "idrid"]).values  # analysis predates EyePACS
    df, X = df[orig].reset_index(drop=True), X[orig]
    df["source"] = series(df)
    df["p"] = M.p_referable(X)
    L = ["# Why DDR validation overstated DDR test (post-hoc, exploratory)", "",
         "## 1. Grade mix by image series and split (DDR, gradable images)", "",
         "| Split | Series | n | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Referable |",
         "|---|---|---|---|---|---|---|---|---|"]
    g = df[(df.dataset == "ddr") & (df.grade != 5)]
    for split in ["train", "valid", "test"]:
        for src in ["ddr007", "ddr_ts"]:
            s = g[(g.split == split) & (g.source == src)]
            frac = s.grade.value_counts(normalize=True).reindex(range(5), fill_value=0)
            L.append(f"| {split} | {'`007-` series' if src == 'ddr007' else 'timestamped'} | "
                     f"{len(s)} | " + " | ".join(f"{100*v:.0f}%" for v in frac) +
                     f" | {100*s.referable.mean():.0f}% |")
    L += ["", "In train and validation every timestamped image is grade 0, so the series alone "
          "separates most healthy from diseased images.", "",
          "## 2. v1 performance by series (frozen binary threshold "
          f"{M.thresholds.t_bin:.3f})", "",
          "| Split | Series | n | AUROC within series | Sensitivity | Specificity |",
          "|---|---|---|---|---|---|"]
    for split in ["valid", "test"]:
        for src in ["ddr007", "ddr_ts"]:
            s = g[(g.split == split) & (g.source == src)]
            y, p = s.referable.values, s.p.values
            auc = f"{roc_auc_score(y, p):.3f}" if 0 < y.mean() < 1 else "n/a (one class)"
            sens = f"{100*(p[y == 1] >= M.thresholds.t_bin).mean():.0f}%" if y.any() else "n/a"
            spec = f"{100*(p[y == 0] < M.thresholds.t_bin).mean():.0f}%" if (y == 0).any() else "n/a"
            L.append(f"| {split} | {src} | {len(s)} | {auc} | {sens} | {spec} |")
    # Can a linear probe tell the sources apart?
    m = df.grade != 5
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    acc = cross_val_score(probe, X[m.values], np.asarray(df.source[m].tolist()), cv=5).mean()
    L += ["", "## 3. The image series is trivially recognisable", "",
          f"A linear probe on the same frozen features identifies the image source "
          f"(DDR `007-`, DDR timestamped, APTOS, IDRiD) with **{100*acc:.1f}%** 5-fold "
          "cross-validated accuracy. Anything correlated with source can be learned as a "
          "shortcut.", ""]
    # Near duplicates
    Z = (X - X.mean(0)) / X.std(0)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    tr = Z[((df.dataset == "ddr") & (df.split == "train")).values]
    L += ["## 4. Near-duplicates are not the explanation", "",
          "| Set | Median cosine to nearest DDR-train image | Share above 0.98 |", "|---|---|---|"]
    for name, mask in [("DDR valid", (df.dataset == "ddr") & (df.split == "valid")),
                       ("DDR test", (df.dataset == "ddr") & (df.split == "test")),
                       ("APTOS", df.dataset == "aptos"), ("IDRiD", df.dataset == "idrid")]:
        q = Z[mask.values]
        mx = np.concatenate([(q[i:i + 500] @ tr.T).max(1) for i in range(0, len(q), 500)])
        L.append(f"| {name} | {np.median(mx):.3f} | {100*(mx > 0.98).mean():.1f}% |")
    (ROOT / "results" / "SHORTCUT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
