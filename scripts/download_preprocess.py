"""Download DDR, APTOS 2019 and IDRiD from public Hugging Face mirrors, preprocess
each image (crop/square/resize to 448 px) and write a manifest CSV.

Raw images are streamed and discarded, so the full 25 GB never sits on disk.

Usage:
    python scripts/download_preprocess.py --out data/proc --workers 8
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retinagate.preprocess import preprocess  # noqa: E402

HF = "https://huggingface.co/datasets"
DDR_REPO = "ctmedtech/DDR-dataset"
APTOS_REPO = "Tejaswini628/aptos-fundus-images"
IDRID_REPO = "amin-nejad/idrid-disease-grading"

session = requests.Session()


def fetch(url: str, retries: int = 6) -> bytes:
    for i in range(retries):
        try:
            r = session.get(url, timeout=120)
            if r.status_code == 429:
                time.sleep(15 * (i + 1))
                continue
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"failed: {url}")


def process_one(url: str, dst: Path) -> bool:
    if dst.exists():
        return True
    img = Image.open(io.BytesIO(fetch(url)))
    preprocess(img).save(dst, quality=93)
    return True


def ddr_rows() -> list[dict]:
    rows = []
    for split in ["train", "valid", "test"]:
        txt = fetch(f"{HF}/{DDR_REPO}/resolve/main/DR_grading/{split}.txt").decode().split()
        for name, lab in zip(txt[0::2], txt[1::2]):
            rows.append(dict(dataset="ddr", split=split, image_id=name.rsplit(".", 1)[0],
                             grade=int(lab),
                             url=f"{HF}/{DDR_REPO}/resolve/main/DR_grading/{split}/{name}"))
    return rows


def aptos_rows() -> list[dict]:
    df = pd.read_csv(io.BytesIO(fetch(f"{HF}/{APTOS_REPO}/resolve/main/data/train.csv")))
    return [dict(dataset="aptos", split="external", image_id=r.id_code, grade=int(r.diagnosis),
                 url=f"{HF}/{APTOS_REPO}/resolve/main/data/train_images/{r.id_code}.png")
            for r in df.itertuples()]


def idrid_rows(out: Path) -> list[dict]:
    """IDRiD is stored as two parquet files; decode them directly."""
    rows = []
    d = out / "idrid"
    d.mkdir(parents=True, exist_ok=True)
    for split, fname in [("train", "train-00000-of-00001-d81b05cdbfbe95cd.parquet"),
                         ("test", "test-00000-of-00001-3eaaa0286c6f240e.parquet")]:
        df = pd.read_parquet(io.BytesIO(fetch(f"{HF}/{IDRID_REPO}/resolve/main/data/{fname}")))
        for i, r in enumerate(df.itertuples()):
            image_id = f"idrid_{split}_{i:03d}"
            dst = d / f"{image_id}.jpg"
            if not dst.exists():
                preprocess(Image.open(io.BytesIO(r.image["bytes"]))).save(dst, quality=93)
            rows.append(dict(dataset="idrid", split="external", image_id=image_id,
                             grade=int(r.label), url="", path=str(dst)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/proc")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="ddr,aptos,idrid")
    args = ap.parse_args()
    out = Path(args.out)
    only = args.only.split(",")

    rows = []
    if "idrid" in only:
        rows += idrid_rows(out)
        print(f"idrid: {len(rows)} images", flush=True)
    todo = []
    if "ddr" in only:
        todo += ddr_rows()
    if "aptos" in only:
        todo += aptos_rows()
    for r in todo:
        d = out / r["dataset"]
        d.mkdir(parents=True, exist_ok=True)
        r["path"] = str(d / f"{r['image_id']}.jpg")

    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process_one, r["url"], Path(r["path"])): r for r in todo}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # keep going; failures are logged
                failed.append((futs[f]["path"], str(e)))
            done += 1
            if done % 250 == 0:
                rate = done / (time.time() - t0)
                print(f"{done}/{len(todo)}  {rate:.1f} img/s  failed={len(failed)}", flush=True)
    rows += [r for r in todo if Path(r["path"]).exists()]
    man = pd.DataFrame(rows).drop(columns=["url"])
    man.to_csv(out.parent / "manifest.csv", index=False)
    print(man.groupby(["dataset", "split"]).size(), flush=True)
    if failed:
        print("FAILED", len(failed), failed[:5])


if __name__ == "__main__":
    main()
