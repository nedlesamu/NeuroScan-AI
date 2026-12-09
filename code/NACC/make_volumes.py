"""
Whole-brain volumes for the 3D model (combo test), from the aligned brains that the pictures were cut from
===========================================================================================================
For the 6,038 SCAN people of SAMPLE/NACC/runs/slices/results_by_cut: SAMPLE/NACC/work/t88/<NACCID>.nii.gz (aligned head x the OASIS
mask, 176 x 208 x 176 at 1 mm) -> cropped to the box around the OASIS brain mask (x 18-155, y 18-189, z 7-152, padded to
138 x 172 x 146) -> averaged in 2 x 2 x 2 blocks (2 mm voxels: 69 x 86 x 73) -> grey = 255 x value / the 99.5th percentile
of that person's brain voxels (clipped; for 3D a percentile instead of the slice rule's brightest voxel, so a single bright
vessel cannot darken a whole brain) -> uint8.
Output (git-ignored): SAMPLE/NACC/work/vol3d/vol_2mm_uint8.npy (people x 69 x 86 x 73) and ids.csv (row order).
USAGE: .venv-nacc/bin/python code/NACC/make_volumes.py [--limit N]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NACC = os.path.join(PROJECT, "SAMPLE", "NACC")
OUT = os.path.join(NACC, "work", "vol3d")
BOX = (slice(18, 156), slice(18, 190), slice(7, 153))        # 138 x 172 x 146


def one(pid):
    v = np.asarray(nib.load(os.path.join(NACC, "work", "t88", pid + ".nii.gz")).dataobj, dtype=np.float32)[BOX]
    v = v.reshape(69, 2, 86, 2, 73, 2).mean((1, 3, 5))
    top = np.percentile(v[v > 0], 99.5)
    return np.clip(np.round(255 * v / top), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    pics = pd.read_csv(os.path.join(PROJECT, "SAMPLE", "NACC", "by_cut", "dataset", "all_pictures.csv"))
    ids = sorted(pics.loc[pics["Cut (z)"] == 99, "Person"].unique())[:a.limit]
    os.makedirs(OUT, exist_ok=True)
    arr = np.lib.format.open_memmap(os.path.join(OUT, "vol_2mm_uint8.npy" if a.limit is None else "test.npy"),
                                    mode="w+", dtype=np.uint8, shape=(len(ids), 69, 86, 73))
    with ProcessPoolExecutor(4) as ex:
        for i, v in enumerate(ex.map(one, ids, chunksize=8)):
            arr[i] = v
            if i % 500 == 0:
                print(f"{i:,} of {len(ids):,}", flush=True)
    arr.flush()
    if a.limit is None:
        pd.DataFrame({"NACCID": ids}).to_csv(os.path.join(OUT, "ids.csv"), index=False)
    nz = (arr[:200] > 0).mean()
    print(f"done: {len(ids):,} volumes, shape {arr.shape[1:]}, brain share of the box (first 200) {nz:.2f}, "
          f"mean grey {arr[:200].mean():.1f}")


if __name__ == "__main__":
    main()
