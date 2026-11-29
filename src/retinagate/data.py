"""Join the manifest with a feature file and derive labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load(features_dir: str | Path, backbone: str, manifest: str | Path):
    man = pd.read_csv(manifest)
    man["image_id"] = man["image_id"].astype(str)
    files = [Path(features_dir) / f"{backbone}.npz"]
    files += sorted(Path(features_dir).glob(f"{backbone}__*.npz"))  # extra datasets
    parts = [np.load(fp, allow_pickle=False) for fp in files if fp.exists()]
    feats = np.concatenate([f["X"] for f in parts])
    key = pd.DataFrame({"image_id": np.concatenate([f["image_id"] for f in parts]).astype(str),
                        "dataset": np.concatenate([f["dataset"] for f in parts]).astype(str)})
    key["row"] = np.arange(len(key))
    df = man.merge(key, on=["image_id", "dataset"], how="inner", validate="one_to_one")
    X = feats[df["row"].values].astype(np.float64)
    df = df.drop(columns="row").reset_index(drop=True)
    df["ungradable"] = (df["grade"] == 5).astype(int)
    df["referable"] = ((df["grade"] >= 2) & (df["grade"] <= 4)).astype(int)
    return df, X


def subset(df, X, dataset: str, split: str | None = None, gradable_only: bool = False):
    m = df["dataset"] == dataset
    if split:
        m &= df["split"] == split
    if gradable_only:
        m &= df["grade"] != 5
    m = m.values
    return df[m].reset_index(drop=True), X[m]
