"""Score the frozen model once on the held-out and external test sets.

Test sets:
    ddr_test   DDR official test split (China; same source as training, held out)
    aptos      APTOS 2019 labelled set (India; never seen in training or selection)
    idrid      IDRiD disease-grading set, train+test (India; never seen)

Usage:
    python scripts/evaluate.py
Writes results/metrics.json, results/RESULTS.md and figures in results/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retinagate import data  # noqa: E402
from retinagate.metrics import (auroc_with_ci, binary_stats, ece,  # noqa: E402
                                reliability, stat_with_ci)
from retinagate.model import LinearHead, ScreeningModel  # noqa: E402
from retinagate.policy import REFER, decide, policy_stats  # noqa: E402

FEAT = ROOT / "features"
MAN = ROOT / "data" / "manifest.csv"
OUT = ROOT / "results"

TESTS = [("ddr_test", "ddr", "test"), ("aptos", "aptos", None), ("idrid", "idrid", None)]
NAMES = {"ddr_test": "DDR test (China, held out)", "aptos": "APTOS 2019 (India, external)",
         "idrid": "IDRiD (India, external)"}


def evaluate_set(model, dfs, Xs, nb, seed):
    y = dfs.referable.values
    grad = dfs.grade.values != 5
    pg = model.p_ungradable(Xs)
    pr = model.p_referable(Xs)
    th = model.thresholds
    r = {"n_images": int(len(dfs)), "n_ungradable_labelled": int((~grad).sum())}
    # Gradability gate (only DDR has ungradable labels).
    if (~grad).any():
        r["gate_auroc"] = auroc_with_ci(dfs.ungradable.values, pg, seed, nb)
        flag = pg >= th.gate
        r["gate_recall_ungradable"] = float(flag[~grad].mean())
        r["gate_false_retake_rate"] = float(flag[grad].mean())
    else:
        r["gate_flag_rate"] = float((pg >= th.gate).mean())
    # Disease model on gradable images, no abstention (comparable to literature).
    yg, pg_r = y[grad], pr[grad]
    pred = (pg_r >= th.t_bin).astype(int)
    r["referable_prevalence"] = float(yg.mean())
    r["auroc"] = auroc_with_ci(yg, pg_r, seed, nb)
    for k in ["sensitivity", "specificity", "ppv", "npv", "missed_per_1000",
              "unnecessary_referrals_per_1000"]:
        r[f"binary_{k}"] = stat_with_ci(yg, pred, k, seed, nb)
    r["binary_counts"] = {k: binary_stats(yg, pred)[k] for k in ["tp", "fn", "tn", "fp"]}
    r["ece"] = ece(yg, pg_r)
    r["reliability"] = reliability(yg, pg_r)
    # Full four-way policy on every image (gate + abstention band).
    dec = decide(pg, pr, th)
    r["policy"] = policy_stats(y, dec)
    r["policy_counts"] = {d: int((dec == d).sum()) for d in np.unique(dec)}
    # For each decision: how many of those eyes were actually referable (graded by experts)?
    r["decision_outcomes"] = {d: {"n": int((dec == d).sum()),
                                  "referable": int(((dec == d) & (y == 1)).sum()),
                                  "ungradable_label": int(((dec == d) & ~grad).sum())}
                              for d in ["refer", "no_refer", "uncertain", "retake"]}
    # Missed referable cases broken down by grade (which eyes slip through?).
    missed = (dec == "no_refer") & (y == 1)
    r["missed_by_grade"] = {int(g): int((missed & (dfs.grade.values == g)).sum()) for g in [2, 3, 4]}
    r["referred_by_grade"] = {int(g): int(((dec == REFER) & (dfs.grade.values == g)).sum())
                              for g in range(6)}
    r["_roc"] = roc_curve(yg, pg_r)
    r["_risk_coverage"] = risk_coverage(yg, pg_r, th.t_bin)
    return r


def risk_coverage(y, p, t):
    """Error rate of the binary decision as the most uncertain cases are deferred."""
    conf = np.abs(p - t)
    order = np.argsort(-conf)
    err = ((p >= t).astype(int) != y)[order]
    cov = np.arange(1, len(y) + 1) / len(y)
    return cov, np.cumsum(err) / np.arange(1, len(y) + 1)


def ablations(nb, seed):
    """Every candidate backbone, re-fit with its validation-chosen C, scored on all tests.
    Reported for transparency; selection used validation only (results/selection.json)."""
    sel = json.loads((OUT / "selection.json").read_text())
    out = {}
    for bb, info in sel["candidates"].items():
        df, X = data.load(FEAT, bb, MAN)
        dtr, Xtr = data.subset(df, X, "ddr", "train", gradable_only=True)
        h = LinearHead.fit(Xtr, dtr.referable.values, info["disease_C"])
        out[bb] = {"val_auroc": info["disease_val_auroc"]}
        for key, ds, split in TESTS:
            dfs, Xs = data.subset(df, X, ds, split, gradable_only=True)
            out[bb][key] = auroc_with_ci(dfs.referable.values, h.logit(Xs), seed, nb)
    return out


def fmt(d, pct=True):
    v, (lo, hi) = d["value"], d["ci"]
    return f"{100*v:.1f}% ({100*lo:.1f}–{100*hi:.1f})" if pct else f"{v:.3f} ({lo:.3f}–{hi:.3f})"


def figures(res, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"ddr_test": "#1f6f8b", "aptos": "#e07a1f", "idrid": "#7a4fb5"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for key, r in res.items():
        fpr, tpr, _ = r["_roc"]
        axes[0].plot(fpr, tpr, color=colors[key],
                     label=f"{NAMES[key]}  AUROC {r['auroc']['value']:.3f}")
        rel = r["reliability"]
        axes[1].plot([b["mean_pred"] for b in rel], [b["frac_pos"] for b in rel], "o-",
                     color=colors[key], label=f"{key}  ECE {r['ece']:.3f}")
        cov, risk = r["_risk_coverage"]
        axes[2].plot(cov, risk, color=colors[key], label=key)
    axes[0].plot([0, 1], [0, 1], ":", color="grey")
    axes[0].set(xlabel="1 − specificity", ylabel="Sensitivity", title="Referable DR: ROC")
    axes[1].plot([0, 1], [0, 1], ":", color="grey")
    axes[1].set(xlabel="Predicted probability", ylabel="Observed fraction referable",
                title="Calibration (gradable images)")
    axes[2].set(xlabel="Coverage (fraction auto-decided)", ylabel="Error rate",
                title="Deferring uncertain cases")
    for a in axes:
        a.legend(fontsize=8, loc="best")
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "evaluation.png", dpi=150)
    plt.close(fig)


def write_markdown(res, abl, model):
    th = model.thresholds
    L = ["# RetinaGate evaluation results", "",
         f"Frozen model: backbone `{model.backbone}`, frozen at {model.meta['frozen_at']} "
         "on DDR validation only. Test sets scored afterwards, once.", "",
         f"Thresholds: gate P(ungradable) ≥ {th.gate:.3f} → retake; "
         f"P(referable) < {th.t_lo:.3f} → no referral; ≥ {th.t_hi:.3f} → refer; "
         f"in between → human grader. Binary operating point {th.t_bin:.3f}.", "",
         "## Referable DR, gradable images, single threshold (no abstention)", "",
         "| Test set | n | Prevalence | AUROC (95% CI) | Sensitivity | Specificity | "
         "Missed / 1,000 | Unnecessary referrals / 1,000 | ECE |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        n = sum(r["binary_counts"].values())
        L.append(f"| {NAMES[k]} | {n} | {100*r['referable_prevalence']:.1f}% | "
                 f"{fmt(r['auroc'], False)} | {fmt(r['binary_sensitivity'])} | "
                 f"{fmt(r['binary_specificity'])} | {r['binary_missed_per_1000']['value']:.0f} | "
                 f"{r['binary_unnecessary_referrals_per_1000']['value']:.0f} | {r['ece']:.3f} |")
    L += ["", "## Full four-way policy, per 1,000 photos screened", "",
          "| Test set | Retake | Human grader | Auto-refer | Auto-clear | Missed referable "
          "(auto-cleared) | Unnecessary auto-referrals | Sensitivity on auto-decided | "
          "Specificity on auto-decided |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        p = r["policy"]
        L.append(f"| {NAMES[k]} | {p['retake_per_1000']:.0f} | {p['uncertain_per_1000']:.0f} | "
                 f"{p['refer_per_1000']:.0f} | {p['no_refer_per_1000']:.0f} | "
                 f"{p['missed_per_1000']:.1f} | {p['unnecessary_referrals_per_1000']:.1f} | "
                 f"{100*p['sensitivity_auto']:.1f}% | {100*p['specificity_auto']:.1f}% |")
    r = res["ddr_test"]
    L += ["", "## Gradability gate (DDR test, the only set with ungradable labels)", "",
          f"AUROC {fmt(r['gate_auroc'], False)}; flags {100*r['gate_recall_ungradable']:.1f}% of "
          f"ungradable photos for retake and {100*r['gate_false_retake_rate']:.1f}% of gradable "
          "photos (false retakes).",
          f"External sets have no ungradable labels; the gate flagged "
          f"{100*res['aptos']['gate_flag_rate']:.1f}% of APTOS and "
          f"{100*res['idrid']['gate_flag_rate']:.1f}% of IDRiD photos.", "",
          "## Missed referable eyes by grade (auto-cleared)", "",
          "| Test set | Moderate (2) | Severe (3) | Proliferative (4) |", "|---|---|---|---|"]
    for k, r in res.items():
        m = r["missed_by_grade"]
        L.append(f"| {NAMES[k]} | {m[2]} | {m[3]} | {m[4]} |")
    L += ["", "## Backbone ablation (AUROC, referable DR, gradable images)", "",
          "Selection used the validation column only.", "",
          "| Features | DDR validation | DDR test | APTOS | IDRiD |", "|---|---|---|---|---|"]
    for bb, a in abl.items():
        L.append(f"| `{bb}` | {a['val_auroc']:.3f} | {fmt(a['ddr_test'], False)} | "
                 f"{fmt(a['aptos'], False)} | {fmt(a['idrid'], False)} |")
    sel = json.loads((OUT / "selection.json").read_text())
    m = sel.get("mlp_ablation_val_auroc", {})
    if m:
        v = np.array(list(m.values()))
        L += ["", f"MLP head instead of logistic regression (validation AUROC, 3 seeds): "
              f"{v.mean():.3f} ± {v.std():.3f}."]
    L += ["", "Bootstrap 95% CIs from 2,000 resamples (seed 0). Figures: "
          "`results/figures/evaluation.png`."]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")


def main():
    model = ScreeningModel.load(ROOT / "models" / "retinagate.json")
    cfg = model.meta["policy"]
    nb, seed = cfg["bootstrap_resamples"], cfg["bootstrap_seed"]
    df, X = data.load(FEAT, model.backbone, MAN)
    res = {}
    for key, ds, split in TESTS:
        dfs, Xs = data.subset(df, X, ds, split)
        res[key] = evaluate_set(model, dfs, Xs, nb, seed)
        print(key, "AUROC", round(res[key]["auroc"]["value"], 3), flush=True)
    abl = ablations(nb, seed)
    figures(res, model)
    write_markdown(res, abl, model)
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}
    (OUT / "metrics.json").write_text(json.dumps(
        {"model": model.backbone, "thresholds": model.thresholds.__dict__, "tests": clean,
         "ablation": abl}, indent=2, default=float))
    print((OUT / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
