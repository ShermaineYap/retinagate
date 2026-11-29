"""Train and freeze RetinaGate v2 exactly as specified in PROTOCOL_V2.md.

Usage: python scripts/train_v2.py  -> models/retinagate_v2.json, results/selection_v2.json
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retinagate import data  # noqa: E402
from retinagate.metrics import (threshold_for_sensitivity,  # noqa: E402
                                threshold_for_specificity)
from retinagate.model import LinearHead, Platt, ScreeningModel  # noqa: E402
from retinagate.policy import Thresholds  # noqa: E402

V1 = ROOT / "models" / "retinagate.json"


def source(df):
    s = np.where(df.image_id.str.match(r"^\d{3}-"), "ddr007", "ddr_ts")
    return np.where(df.dataset == "ddr", s, df.dataset)


def main():
    cfg = json.loads((ROOT / "configs" / "policy.json").read_text())
    v1 = ScreeningModel.load(V1)
    df, X = data.load(ROOT / "features", v1.backbone, ROOT / "data" / "manifest.csv")
    df["source"] = source(df)
    # Development pool only. EyePACS (the v2 test set) must never enter training, even if
    # its features exist on disk when this script is re-run.
    keep = df.dataset.isin(["ddr", "aptos", "idrid"]) & (df.grade != 5) \
        & ~((df.source == "ddr_ts") & df.split.isin(["train", "valid"]))
    df, X = df[keep.values].reset_index(drop=True), X[keep.values]
    strata = df.source + "_" + df.referable.astype(str)
    idx_tr, idx_va = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0,
                                      stratify=strata)
    Xtr, ytr, Xva, yva = X[idx_tr], df.referable.values[idx_tr], X[idx_va], df.referable.values[idx_va]

    grid = {}
    best = None
    for C in cfg["C_grid"]:
        h = LinearHead.fit(Xtr, ytr, C)
        auc = roc_auc_score(yva, h.logit(Xva))
        grid[str(C)] = auc
        if best is None or auc > best[1]:
            best = (h, auc)
    head, val_auc = best
    platt = Platt.fit(head.logit(Xva), yva)
    p_va = platt(head.logit(Xva))
    t_bin = threshold_for_sensitivity(yva, p_va, cfg["binary_sensitivity_target"])
    t_lo = threshold_for_sensitivity(yva, p_va, cfg["no_refer_sensitivity_target"])
    t_hi = threshold_for_specificity(yva, p_va, cfg["refer_specificity_target"])
    if t_hi < t_lo:
        t_lo = t_hi = t_bin
    th = Thresholds(gate=v1.thresholds.gate, t_lo=t_lo, t_hi=t_hi, t_bin=t_bin)

    per_source = {}
    dva = df.iloc[idx_va]
    for s in sorted(dva.source.unique()):
        m = (dva.source == s).values
        y, p = yva[m], p_va[m]
        per_source[s] = dict(n=int(m.sum()), prevalence=float(y.mean()),
                             auroc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None,
                             sensitivity=float((p[y == 1] >= t_bin).mean()),
                             specificity=float((p[y == 0] < t_bin).mean()))
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    sel = dict(created=now, protocol="PROTOCOL_V2.md", n_train=int(len(idx_tr)),
               n_val=int(len(idx_va)), train_sources=df.iloc[idx_tr].source.value_counts().to_dict(),
               C_grid_val_auroc=grid, chosen_C=head.C, val_auroc=val_auc,
               thresholds=th.__dict__, val_per_source=per_source)
    meta = dict(v1.meta, frozen_at=now, version="v2", selected_on="pooled validation per PROTOCOL_V2.md",
                train_n=int(len(idx_tr)), val_n=int(len(idx_va)))
    ScreeningModel(v1.backbone, v1.gate, head, platt, th, meta).save(ROOT / "models" / "retinagate_v2.json")
    (ROOT / "results" / "selection_v2.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
