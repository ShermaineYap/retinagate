"""The four-way screening decision.

    RETAKE     the gradability model says the photo is probably ungradable
    REFER      calibrated P(referable DR) >= t_hi
    NO_REFER   calibrated P(referable DR) <  t_lo
    UNCERTAIN  t_lo <= P < t_hi  -> send to a human grader

All thresholds are chosen on the DDR validation split only and then frozen
(configs/frozen.json) before any test set is scored.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RETAKE, REFER, NO_REFER, UNCERTAIN = "retake", "refer", "no_refer", "uncertain"


@dataclass
class Thresholds:
    gate: float     # P(ungradable) at or above this -> RETAKE
    t_lo: float     # below -> NO_REFER
    t_hi: float     # at or above -> REFER
    t_bin: float    # single binary operating point (for comparison, no abstention)


def decide(p_ungradable: np.ndarray, p_referable: np.ndarray, th: Thresholds) -> np.ndarray:
    p_ungradable = np.asarray(p_ungradable)
    p_referable = np.asarray(p_referable)
    out = np.full(p_referable.shape, UNCERTAIN, dtype=object)
    out[p_referable < th.t_lo] = NO_REFER
    out[p_referable >= th.t_hi] = REFER
    out[p_ungradable >= th.gate] = RETAKE
    return out


def policy_stats(y_ref: np.ndarray, decisions: np.ndarray) -> dict:
    """Outcome counts per 1,000 photos screened.

    y_ref: 1 if referable DR (grade >= 2), 0 otherwise.
    A *missed* case is a referable eye that the system cleared (NO_REFER).
    RETAKE and UNCERTAIN go to a human, so they are not misses, but they cost work.
    """
    n = len(y_ref)
    d = decisions
    auto = (d == REFER) | (d == NO_REFER)
    pos = y_ref == 1
    missed = int(((d == NO_REFER) & pos).sum())
    unnecessary = int(((d == REFER) & ~pos).sum())
    auto_pos = int((auto & pos).sum())
    auto_neg = int((auto & ~pos).sum())
    return dict(
        n=n,
        retake_per_1000=1000 * float((d == RETAKE).mean()),
        uncertain_per_1000=1000 * float((d == UNCERTAIN).mean()),
        refer_per_1000=1000 * float((d == REFER).mean()),
        no_refer_per_1000=1000 * float((d == NO_REFER).mean()),
        missed_per_1000=1000 * missed / n,
        unnecessary_referrals_per_1000=1000 * unnecessary / n,
        auto_decided_fraction=float(auto.mean()),
        sensitivity_auto=((d == REFER) & pos).sum() / max(auto_pos, 1),
        specificity_auto=((d == NO_REFER) & ~pos).sum() / max(auto_neg, 1),
        prevalence=float(pos.mean()),
    )
