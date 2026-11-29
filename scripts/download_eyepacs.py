"""Draw the v2 test set from EyePACS (PROTOCOL_V2.md) and preprocess it.

One eye per patient, 3,000 patients, seed 0. The draw uses patient IDs only.
Images are read straight out of the remote zip with HTTP range requests, so
the 6.5 GB archive is never downloaded in full.

Usage: python scripts/download_eyepacs.py
Appends rows (dataset=eyepacs, split=external) to data/manifest.csv.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retinagate.preprocess import preprocess  # noqa: E402

REPO = "ctmedtech/EYEPACS"
N_PATIENTS, SEED = 3000, 0


def main():
    out = ROOT / "data" / "proc" / "eyepacs"
    out.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(hf_hub_download(REPO, "trainLabels.csv", repo_type="dataset"))
    labels["patient"] = labels.image.str.split("_").str[0]
    rng = np.random.default_rng(SEED)
    patients = np.sort(labels.patient.unique())
    chosen = rng.choice(patients, N_PATIENTS, replace=False)
    eyes = rng.choice(["left", "right"], N_PATIENTS)
    wanted = {f"{p}_{e}" for p, e in zip(chosen, eyes)}

    fs = HfFileSystem()
    with fs.open(f"datasets/{REPO}/EYEPACS.zip", "rb", block_size=2**20) as fh:
        zf = zipfile.ZipFile(fh)
        members = {Path(n).stem: n for n in zf.namelist()
                   if n.lower().endswith((".jpeg", ".jpg", ".png"))}
        missing = wanted - set(members)
        print(f"{len(members)} images in zip; {len(wanted)} wanted; {len(missing)} missing", flush=True)
        rows = []
        for i, stem in enumerate(sorted(wanted - missing)):
            dst = out / f"{stem}.jpg"
            if not dst.exists():
                img = Image.open(io.BytesIO(zf.read(members[stem])))
                preprocess(img).save(dst, quality=93)
            rows.append(dict(dataset="eyepacs", split="external", image_id=stem,
                             path=str(dst.relative_to(ROOT))))
            if i % 200 == 0:
                print(i, flush=True)
    new = pd.DataFrame(rows).merge(labels[["image", "level"]].rename(
        columns={"image": "image_id", "level": "grade"}), on="image_id")
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    man = pd.concat([man[man.dataset != "eyepacs"], new[man.columns]], ignore_index=True)
    man.to_csv(ROOT / "data" / "manifest.csv", index=False)
    print("eyepacs rows:", len(new))


if __name__ == "__main__":
    main()
