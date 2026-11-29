"""Model selection and threshold setting on DDR *validation only*, then freeze.

Nothing in this script reads DDR test, APTOS or IDRiD labels.

Usage:
    python scripts/select_and_freeze.py
Writes:
    models/retinagate.json        frozen model (weights + calibration + thresholds)
    results/selection.json        validation scores for every candidate
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retinagate import data  # noqa: E402
from retinagate.metrics import (threshold_for_sensitivity,  # noqa: E402
                                threshold_for_specificity)
from retinagate.model import LinearHead, Platt, ScreeningModel, sigmoid  # noqa: E402
from retinagate.policy import Thresholds  # noqa: E402

FEAT = ROOT / "features"
MAN = ROOT / "data" / "manifest.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def fit_best(Xtr, ytr, Xva, yva, grid):
    scores = {}
    best = None
    for C in grid:
        h = LinearHead.fit(Xtr, ytr, C)
        auc = roc_auc_score(yva, h.logit(Xva))
        scores[str(C)] = auc
        if best is None or auc > best[1]:
            best = (h, auc)
    return best[0], best[1], scores


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "policy.json").read_text())
    selection = {"created": dt.datetime.now(dt.timezone.utc).isoformat(), "candidates": {}}
    fitted = {}
    for bb in cfg["candidate_backbones"] + [cfg["baseline"]]:
        if not (FEAT / f"{bb}.npz").exists():
            print("skip (no features):", bb)
            continue
        df, X = data.load(FEAT, bb, MAN)
        dtr, Xtr = data.subset(df, X, "ddr", "train")
        dva, Xva = data.subset(df, X, "ddr", "valid")
        gate, gate_auc, gate_scores = fit_best(Xtr, dtr.ungradable.values, Xva,
                                               dva.ungradable.values, cfg["C_grid"])
        g_tr, g_va = dtr.grade.values != 5, dva.grade.values != 5
        dis, dis_auc, dis_scores = fit_best(Xtr[g_tr], dtr.referable.values[g_tr], Xva[g_va],
                                            dva.referable.values[g_va], cfg["C_grid"])
        selection["candidates"][bb] = dict(
            dim=int(X.shape[1]), feature_sha=sha(FEAT / f"{bb}.npz"),
            gate_val_auroc=gate_auc, gate_C=gate.C, gate_grid=gate_scores,
            disease_val_auroc=dis_auc, disease_C=dis.C, disease_grid=dis_scores)
        fitted[bb] = (gate, dis, df, X)
        print(f"{bb:20s} gate AUROC {gate_auc:.3f}  referable AUROC {dis_auc:.3f}", flush=True)

    deep = [b for b in cfg["candidate_backbones"] if b in fitted]
    chosen = max(deep, key=lambda b: selection["candidates"][b]["disease_val_auroc"])
    selection["chosen_backbone"] = chosen
    gate, dis, df, X = fitted[chosen]
    dtr, Xtr = data.subset(df, X, "ddr", "train", gradable_only=True)
    dva_all, Xva_all = data.subset(df, X, "ddr", "valid")
    dva, Xva = data.subset(df, X, "ddr", "valid", gradable_only=True)

    # Ablation (validation): small MLP head, 3 seeds, same features.
    mlp = {}
    for s in cfg["mlp_seeds"]:
        clf = make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, max_iter=300,
                                                            early_stopping=True, random_state=s))
        clf.fit(Xtr, dtr.referable.values)
        mlp[s] = float(roc_auc_score(dva.referable.values, clf.predict_proba(Xva)[:, 1]))
    selection["mlp_ablation_val_auroc"] = mlp
    print("MLP val AUROC by seed", mlp)

    # Calibration and thresholds, all on validation.
    platt = Platt.fit(dis.logit(Xva), dva.referable.values)
    p_va = platt(dis.logit(Xva))
    y_va = dva.referable.values
    pg_va = sigmoid(gate.logit(Xva_all))
    gate_t = threshold_for_specificity(dva_all.ungradable.values, pg_va,
                                       cfg["gate_specificity_target"])
    t_bin = threshold_for_sensitivity(y_va, p_va, cfg["binary_sensitivity_target"])
    t_lo = threshold_for_sensitivity(y_va, p_va, cfg["no_refer_sensitivity_target"])
    t_hi = threshold_for_specificity(y_va, p_va, cfg["refer_specificity_target"])
    if t_hi < t_lo:  # degenerate: no abstention band possible
        t_lo = t_hi = t_bin
    th = Thresholds(gate=gate_t, t_lo=t_lo, t_hi=t_hi, t_bin=t_bin)
    selection["thresholds"] = th.__dict__
    print("thresholds", th)

    meta = dict(frozen_at=selection["created"], selected_on="DDR validation split only",
                feature_sha=selection["candidates"][chosen]["feature_sha"],
                policy=cfg, train_n=int(len(dtr)), val_n=int(len(dva)))
    model = ScreeningModel(chosen, gate, dis, platt, th, meta)
    (ROOT / "models").mkdir(exist_ok=True)
    model.save(ROOT / "models" / "retinagate.json")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "selection.json").write_text(json.dumps(selection, indent=2))
    print("frozen ->", ROOT / "models" / "retinagate.json")


if __name__ == "__main__":
    main()
