"""Linear heads on frozen features, stored as plain JSON (no pickles).

Two heads share one backbone:
    gate     P(ungradable)          trained on DDR train, label 5 vs 0-4
    disease  P(referable DR)        trained on DDR train gradable images, grade >= 2 vs 0-1
The disease logit is Platt-calibrated on DDR validation.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .policy import Thresholds


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class LinearHead:
    mean: list
    scale: list
    coef: list
    intercept: float
    C: float

    @classmethod
    def fit(cls, X, y, C: float, class_weight=None) -> "LinearHead":
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(C=C, max_iter=5000, class_weight=class_weight)
        lr.fit(sc.transform(X), y)
        return cls(sc.mean_.tolist(), sc.scale_.tolist(), lr.coef_[0].tolist(),
                   float(lr.intercept_[0]), C)

    def _arrays(self):
        if not hasattr(self, "_cache"):
            self._cache = (np.asarray(self.mean), np.asarray(self.scale), np.asarray(self.coef))
        return self._cache

    def logit(self, X: np.ndarray) -> np.ndarray:
        m, s, w = self._arrays()
        return ((X - m) / s) @ w + self.intercept

    def token_scores(self, tokens: np.ndarray) -> np.ndarray:
        """Per-position scores whose mean (plus intercept) equals the logit exactly.

        Because the image feature is the mean of the tokens and the head is linear,
        logit = intercept + mean_n[ ((t_n - mean) / scale) @ w ].
        """
        m, s, w = self._arrays()
        return ((tokens - m) / s) @ w


@dataclass
class Platt:
    a: float
    b: float

    @classmethod
    def fit(cls, logits, y) -> "Platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(logits)[:, None], y)
        return cls(float(lr.coef_[0, 0]), float(lr.intercept_[0]))

    def __call__(self, logits):
        return sigmoid(self.a * np.asarray(logits) + self.b)


@dataclass
class ScreeningModel:
    backbone: str
    gate: LinearHead
    disease: LinearHead
    platt: Platt
    thresholds: Thresholds
    meta: dict

    def p_ungradable(self, X):
        return sigmoid(self.gate.logit(X))

    def p_referable(self, X):
        return self.platt(self.disease.logit(X))

    def save(self, path: str | Path) -> None:
        d = dict(backbone=self.backbone, gate=asdict(self.gate), disease=asdict(self.disease),
                 platt=asdict(self.platt), thresholds=asdict(self.thresholds), meta=self.meta)
        Path(path).write_text(json.dumps(d))

    @classmethod
    def load(cls, path: str | Path) -> "ScreeningModel":
        d = json.loads(Path(path).read_text())
        return cls(d["backbone"], LinearHead(**d["gate"]), LinearHead(**d["disease"]),
                   Platt(**d["platt"]), Thresholds(**d["thresholds"]), d["meta"])
