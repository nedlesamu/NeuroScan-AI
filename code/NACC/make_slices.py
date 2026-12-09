"""
Cut more axial slices from the aligned brains, with the same recipe as slice 29 (z 99), for the slice experiment
==============================================================================================================
The 7 levels are every 10 mm: z 59, 69, 79, 89, 99, 109, 119 (z 99 = Kaggle slice 29, the project's slice; Kaggle-style
numbers -11, -1, 9, 19, 29, 39, 49).
  nacc   from SAMPLE/NACC/work/t88/<NACCID>.nii.gz (the aligned head x the OASIS mask, made by preprocess.py)
         -> SAMPLE/NACC/work/pictures_z<z>/<NACCID>.png, for the SCAN people (git-ignored)
  oasis  from the OASIS-1 *_t88_masked_gfc volumes of the 200 Kaggle people
         -> SAMPLE/OASIS-1/slices/z<z>/<Category>/<Person>.png (git-ignored)
Grey = round(255 x voxel / brightest voxel of that slice), rows = y (back to front), columns = x, exactly as preprocess.py
and the Kaggle pictures. Checks printed at the end: z 99 cut this way against the stored NACC picture and against the
Kaggle JPG (both should be near-identical).

USAGE: .venv-nacc/bin/python code/NACC/make_slices.py nacc oasis [--limit N]
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NACC = os.path.join(PROJECT, "SAMPLE", "NACC")
T88 = os.path.join(NACC, "work", "t88")
OASIS_SRC = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "extracted", "OASIS1")
OASIS_OUT = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "slices")
SLICES = (59, 69, 79, 89, 99, 109, 119)


def picture(s):
    s = np.clip(np.asarray(s, dtype=np.float64), 0, None)
    return np.round(255 * s / s.max()).astype(np.uint8) if s.max() > 0 else np.zeros_like(s, np.uint8)


def cut_nacc(p):
    outs = [os.path.join(NACC, "work", f"pictures_z{z}", p + ".png") for z in SLICES]
    if all(os.path.exists(o) for o in outs):
        return 0
    vol = np.asarray(nib.load(os.path.join(T88, p + ".nii.gz")).dataobj)
    for z, o in zip(SLICES, outs):
        Image.fromarray(picture(vol[:, :, z]).T).save(o + ".tmp.png")
        os.replace(o + ".tmp.png", o)
    return 1


def nacc(limit=None):
    man = pd.read_csv(os.path.join(NACC, "scan_t1", "manifest.csv"), usecols=["NACCID"])
    ids = [p for p in man["NACCID"] if os.path.exists(os.path.join(T88, p + ".nii.gz"))]
    ids = ids[:limit] if limit else ids
    for z in SLICES:
        os.makedirs(os.path.join(NACC, "work", f"pictures_z{z}"), exist_ok=True)
    with ProcessPoolExecutor(2) as ex:
        made = sum(ex.map(cut_nacc, ids, chunksize=20))
    print(f"NACC: {len(ids):,} SCAN people with an aligned brain; pictures made now for {made:,} (the rest existed)")
    rng = np.random.RandomState(5)
    corr, diff = [], []
    for p in rng.choice(ids, min(100, len(ids)), replace=False):
        a = np.asarray(Image.open(os.path.join(NACC, "work", "pictures_z99", p + ".png")), float)
        b = np.asarray(Image.open(os.path.join(NACC, "pictures", p + ".png")), float)
        corr.append(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        diff.append(np.abs(a - b).mean())
    print(f"   check: z 99 cut from the aligned brain vs the stored slice-29 picture ({len(corr)} people): correlation "
          f"min {min(corr):.5f}, mean grey difference {np.mean(diff):.2f} of 255")


def oasis():
    sp = pd.read_csv(os.path.join(PROJECT, "SAMPLE", "KAGGLE", "splits", "trial_1_split.csv"))[["Category", "Person", "File"]]
    mp = pd.read_csv(os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "kaggle_to_oasis1_mapping.csv"))[["Category", "Person", "Session_ID"]]
    ka = sp.merge(mp, on=["Category", "Person"])
    assert len(ka) == 200
    corr = []
    for r in ka.itertuples():
        f = glob.glob(os.path.join(OASIS_SRC, r.Session_ID, "*_t88_masked_gfc.img"))[0]
        vol = np.asarray(nib.load(f).dataobj, dtype=np.float32).squeeze()
        for z in SLICES:
            out = os.path.join(OASIS_OUT, f"z{z}", r.Category)
            os.makedirs(out, exist_ok=True)
            Image.fromarray(picture(vol[:, :, z]).T).save(os.path.join(out, f"{r.Person}.png"))
        a = np.asarray(Image.open(os.path.join(OASIS_OUT, "z99", r.Category, f"{r.Person}.png")), float)
        b = np.asarray(Image.open(os.path.join(PROJECT, "SAMPLE", "KAGGLE", "OriginalDataset", r.Category, r.File)).convert("L"), float)
        corr.append(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    print(f"OASIS: 7 slices made for the 200 Kaggle people; check: z 99 cut from the volume vs the Kaggle slice-29 JPG: "
          f"correlation min {min(corr):.4f}, median {np.median(corr):.4f} (the JPG adds compression noise)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["nacc", "oasis"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if "oasis" in a.what:
        oasis()
    if "nacc" in a.what:
        nacc(a.limit)
