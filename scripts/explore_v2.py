"""Exploratory (not in PROTOCOL_V2.md): where v2 fails on EyePACS.
Usage: python scripts/explore_v2.py  -> appends to results/RESULTS_V2.md"""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retinagate import data  # noqa: E402
from retinagate.model import ScreeningModel  # noqa: E402
from retinagate.policy import decide  # noqa: E402

v2 = ScreeningModel.load(ROOT / "models" / "retinagate_v2.json")
df, X = data.load(ROOT / "features", v2.backbone, ROOT / "data" / "manifest.csv")
m = (df.dataset == "eyepacs").values
X, y, g = X[m], df.referable.values[m], df.grade.values[m]
pg, pr = v2.p_ungradable(X), v2.p_referable(X)
dec = decide(pg, pr, v2.thresholds)
passed = pg < v2.thresholds.gate
L = ["", "## Exploratory (not pre-specified)", "",
     "**What happened to each grade under the v2 four-way policy (EyePACS):**", "",
     "| Grade | n | Auto-refer | Human grader | Retake | Auto-cleared |", "|---|---|---|---|---|---|"]
for k in range(5):
    s = g == k
    c = {d: int(((dec == d) & s).sum()) for d in ["refer", "uncertain", "retake", "no_refer"]}
    L.append(f"| {k} | {int(s.sum())} | {c['refer']} | {c['uncertain']} | {c['retake']} | {c['no_refer']} |")
st = g >= 3
L += ["", f"Sight-threatening eyes (grade 3–4, n={int(st.sum())}): "
      f"{int(((dec=='no_refer') & st).sum())} auto-cleared.", "",
      f"AUROC on photos the gate passed: {roc_auc_score(y[passed], pr[passed]):.3f} "
      f"(n={int(passed.sum())}); on photos it flagged for retake: "
      f"{roc_auc_score(y[~passed], pr[~passed]):.3f} (n={int((~passed).sum())})."]
with open(ROOT / "results" / "RESULTS_V2.md", "a") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L))
