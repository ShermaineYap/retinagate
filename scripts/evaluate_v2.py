"""Score frozen v2 on the untouched EyePACS sample, per PROTOCOL_V2.md.

Also scores frozen v1 on the same photos (an extra comparison, not in the
protocol; v1 was frozen long before EyePACS was downloaded, so it is a clean
external test for v1 as well).

Usage: python scripts/evaluate_v2.py -> results/RESULTS_V2.md, results/metrics_v2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retinagate import data  # noqa: E402
from retinagate.metrics import (auroc_with_ci, binary_stats, ece,  # noqa: E402
                                stat_with_ci, threshold_for_sensitivity,
                                threshold_for_specificity)
from retinagate.model import Platt, ScreeningModel  # noqa: E402
from retinagate.policy import Thresholds, decide, policy_stats  # noqa: E402

N_CAL, REPEATS = 200, 200


def score(model, X, y, nb, seed):
    pg, pr = model.p_ungradable(X), model.p_referable(X)
    th = model.thresholds
    pred = (pr >= th.t_bin).astype(int)
    r = dict(n=int(len(y)), prevalence=float(y.mean()), auroc=auroc_with_ci(y, pr, seed, nb),
             ece=ece(y, pr))
    for k in ["sensitivity", "specificity", "ppv", "npv", "missed_per_1000",
              "unnecessary_referrals_per_1000"]:
        r[f"binary_{k}"] = stat_with_ci(y, pred, k, seed, nb)
    dec = decide(pg, pr, th)
    r["policy"] = policy_stats(y, dec)
    r["decision_outcomes"] = {d: {"n": int((dec == d).sum()), "referable": int(((dec == d) & (y == 1)).sum())}
                              for d in ["refer", "no_refer", "uncertain", "retake"]}
    return r


def local_recalibration(model, X, y, cfg):
    """Endpoint 4: refit Platt + thresholds on 200 local images, test on the rest."""
    logit = model.disease.logit(X)
    pg = model.p_ungradable(X)
    rows = []
    for s in range(REPEATS):
        rng = np.random.default_rng(s)
        idx = rng.permutation(len(y))
        cal, ev = idx[:N_CAL], idx[N_CAL:]
        platt = Platt.fit(logit[cal], y[cal])
        pc = platt(logit[cal])
        t_bin = threshold_for_sensitivity(y[cal], pc, cfg["binary_sensitivity_target"])
        t_lo = threshold_for_sensitivity(y[cal], pc, cfg["no_refer_sensitivity_target"])
        t_hi = threshold_for_specificity(y[cal], pc, cfg["refer_specificity_target"])
        if t_hi < t_lo:
            t_lo = t_hi = t_bin
        pe = platt(logit[ev])
        b = binary_stats(y[ev], (pe >= t_bin).astype(int))
        pol = policy_stats(y[ev], decide(pg[ev], pe, Thresholds(model.thresholds.gate, t_lo, t_hi, t_bin)))
        rows.append(dict(sensitivity=b["sensitivity"], specificity=b["specificity"],
                         missed_per_1000=b["missed_per_1000"],
                         unnecessary_referrals_per_1000=b["unnecessary_referrals_per_1000"],
                         policy_missed_per_1000=pol["missed_per_1000"],
                         policy_unnecessary_per_1000=pol["unnecessary_referrals_per_1000"],
                         human_grader_per_1000=pol["uncertain_per_1000"],
                         retake_per_1000=pol["retake_per_1000"]))
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        out[k] = dict(median=float(np.median(v)), p2_5=float(np.quantile(v, 0.025)),
                      p97_5=float(np.quantile(v, 0.975)))
    return out


def pct(d):
    return f"{100*d['value']:.1f}% ({100*d['ci'][0]:.1f}–{100*d['ci'][1]:.1f})"


def main():
    v2 = ScreeningModel.load(ROOT / "models" / "retinagate_v2.json")
    v1 = ScreeningModel.load(ROOT / "models" / "retinagate.json")
    cfg = v2.meta["policy"]
    nb, seed = cfg["bootstrap_resamples"], cfg["bootstrap_seed"]
    df, X = data.load(ROOT / "features", v2.backbone, ROOT / "data" / "manifest.csv")
    m = (df.dataset == "eyepacs").values
    X, y, grades = X[m], df.referable.values[m], df.grade.values[m]
    res = {"v2": score(v2, X, y, nb, seed), "v1": score(v1, X, y, nb, seed)}
    res["v2"]["local_recalibration"] = local_recalibration(v2, X, y, cfg)
    res["grade_counts"] = {int(g): int((grades == g).sum()) for g in range(5)}
    (ROOT / "results" / "metrics_v2.json").write_text(json.dumps(res, indent=2, default=float))

    L = ["# RetinaGate v2 on EyePACS (USA): the untouched test set", "",
         f"Protocol: `PROTOCOL_V2.md`, committed before EyePACS was downloaded. "
         f"{res['v2']['n']:,} photos, one eye per patient, referable prevalence "
         f"{100*res['v2']['prevalence']:.1f}%. Grades: {res['grade_counts']}.", "",
         "## Endpoints 1–2: ranking and frozen binary threshold", "",
         "| Model | AUROC (95% CI) | Sensitivity | Specificity | Missed / 1,000 | "
         "Unnecessary referrals / 1,000 | ECE |", "|---|---|---|---|---|---|---|"]
    for k, label in [("v2", "**v2** (protocol)"), ("v1", "v1 (extra comparison)")]:
        r = res[k]
        L.append(f"| {label} | {r['auroc']['value']:.3f} ({r['auroc']['ci'][0]:.3f}–"
                 f"{r['auroc']['ci'][1]:.3f}) | {pct(r['binary_sensitivity'])} | "
                 f"{pct(r['binary_specificity'])} | {r['binary_missed_per_1000']['value']:.0f} | "
                 f"{r['binary_unnecessary_referrals_per_1000']['value']:.0f} | {r['ece']:.3f} |")
    L += ["", "## Endpoint 3: four-way policy, per 1,000 photos", "",
          "| Model | Retake | Human grader | Auto-refer | Auto-clear | Missed (auto-cleared) | "
          "Unnecessary auto-referrals |", "|---|---|---|---|---|---|---|"]
    for k in ["v2", "v1"]:
        p = res[k]["policy"]
        L.append(f"| {k} | {p['retake_per_1000']:.0f} | {p['uncertain_per_1000']:.0f} | "
                 f"{p['refer_per_1000']:.0f} | {p['no_refer_per_1000']:.0f} | "
                 f"{p['missed_per_1000']:.1f} | {p['unnecessary_referrals_per_1000']:.1f} |")
    lr = res["v2"]["local_recalibration"]

    def q(k, scale=100, unit="%"):
        d = lr[k]
        return f"{scale*d['median']:.1f}{unit} ({scale*d['p2_5']:.1f}–{scale*d['p97_5']:.1f})"
    L += ["", f"## Endpoint 4: local recalibration on {N_CAL} photos ({REPEATS} random draws)", "",
          "Median (2.5–97.5 percentile across draws), scored on the remaining photos.", "",
          "| Measure | After local recalibration |", "|---|---|",
          f"| Sensitivity (binary) | {q('sensitivity')} |",
          f"| Specificity (binary) | {q('specificity')} |",
          f"| Missed / 1,000 (binary) | {q('missed_per_1000', 1, '')} |",
          f"| Unnecessary referrals / 1,000 (binary) | {q('unnecessary_referrals_per_1000', 1, '')} |",
          f"| Four-way: missed / 1,000 | {q('policy_missed_per_1000', 1, '')} |",
          f"| Four-way: unnecessary auto-referrals / 1,000 | {q('policy_unnecessary_per_1000', 1, '')} |",
          f"| Four-way: human grader / 1,000 | {q('human_grader_per_1000', 1, '')} |",
          f"| Four-way: retake / 1,000 | {q('retake_per_1000', 1, '')} |"]
    (ROOT / "results" / "RESULTS_V2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
