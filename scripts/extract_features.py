"""Extract mean-pooled frozen-backbone features for every image in the manifest.

Usage:
    python scripts/extract_features.py --backbone effb0_448 --manifest data/proc/manifest.csv
Writes features/<backbone>.npz with arrays: X (n,D) float32, image_id, dataset.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retinagate.backbones import SPECS, Backbone  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(SPECS) + ["handcrafted"])
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out", default="features")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N rows only")
    ap.add_argument("--dataset", default="", help="only this dataset; saves <backbone>__<dataset>.npz")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    man = pd.read_csv(args.manifest)
    if args.dataset:
        man = man[man.dataset == args.dataset].reset_index(drop=True)
    else:  # the original four-dataset feature file
        man = man[man.dataset.isin(["ddr", "aptos", "idrid"])].reset_index(drop=True)
    if args.limit:
        man = man.head(args.limit)
    if args.backbone == "handcrafted":
        from retinagate.handcrafted import handcrafted_features

        def embed(imgs):
            return np.stack([handcrafted_features(im) for im in imgs])
    else:
        embed = Backbone(SPECS[args.backbone]).embed
    feats, t0 = [], time.time()
    paths = man["path"].tolist()
    for i in range(0, len(paths), args.batch):
        imgs = [Image.open(p) for p in paths[i:i + args.batch]]
        feats.append(embed(imgs).astype(np.float32))
        if (i // args.batch) % 20 == 0:
            done = i + len(imgs)
            rate = done / (time.time() - t0)
            print(f"{done}/{len(paths)} {rate:.1f} img/s eta {(len(paths)-done)/rate/60:.1f} min",
                  flush=True)
    X = np.concatenate(feats)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(args.out) / (f"{args.backbone}__{args.dataset}.npz" if args.dataset
                                         else f"{args.backbone}.npz"), X=X,
                        image_id=np.asarray(man["image_id"].astype(str).tolist(), dtype=str),
                        dataset=np.asarray(man["dataset"].tolist(), dtype=str))
    print("saved", X.shape, f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
