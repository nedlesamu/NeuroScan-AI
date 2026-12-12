"""
Pack the 10,019 aligned MRI scans (NACC SCAN 3T, older NACC 1.5T/3T, and OASIS-1 1.5T) into fast uint8 NumPy caches
read by code/pooled/train_pooled.py:
  SAMPLE/OASIS-1/vol3d/          all_people_vol_2mm_uint8.npy, all_people_slices_7heights_uint8.npy,
                                 all_people_slices_anatomy.csv, all_people_ids.csv
  SAMPLE/NACC/work/pooled_cache/ nacc_vol_2mm_uint8.npy, nacc_slices_7heights_uint8.npy, nacc_people.csv
Prints aggregate counts only; never prints individual NACC IDs.
USAGE: .venv-nacc/bin/python code/pooled/pack_pooled_cache.py
"""
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(PROJECT, "code")
sys.path.insert(0, os.path.join(CODE, "NACC"))
import experiments as E  # noqa: E402
import make_volumes as MV  # noqa: E402

HEIGHTS = [59, 69, 79, 89, 99, 109, 119]
STAGE_OF_CDR = {0.0: "NonDemented", 0.5: "VeryMildDemented", 1.0: "MildDemented", 2.0: "ModerateDemented",
                3.0: "ModerateDemented"}

OASIS_SRC = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "extracted", "OASIS1")
OASIS_TAB = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "oasis1_sessions.csv")
OASIS_OUT = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "vol3d")

NACC_T88 = os.path.join(PROJECT, "SAMPLE", "NACC", "work", "t88")       # aligned brains written by code/NACC/preprocess.py
NACC_OUT = os.path.join(PROJECT, "SAMPLE", "NACC", "work", "pooled_cache")


def to_volume(v):
    """Downsample cropped OASIS brain box to 2 mm (69 x 86 x 73) uint8."""
    v = v[MV.BOX].reshape(69, 2, 86, 2, 73, 2).mean((1, 3, 5))
    pos = v[v > 0]
    top = np.percentile(pos, 99.5) if len(pos) else 1.0
    return np.clip(np.round(255.0 * v / max(float(top), 1.0)), 0, 255).astype(np.uint8)


def to_slices(v):
    """Extract the 7 axial slice heights (z 59..119) scaled to uint8 per slice."""
    out = np.zeros((len(HEIGHTS), 208, 176), dtype=np.uint8)
    for j, z in enumerate(HEIGHTS):
        s = v[:, :, z].T
        out[j] = np.round(255.0 * s / max(float(s.max()), 1.0)).astype(np.uint8)
    return out


def pack_oasis():
    os.makedirs(OASIS_OUT, exist_ok=True)
    vp = os.path.join(OASIS_OUT, "all_people_vol_2mm_uint8.npy")
    sp = os.path.join(OASIS_OUT, "all_people_slices_7heights_uint8.npy")
    ap = os.path.join(OASIS_OUT, "all_people_slices_anatomy.csv")
    ip = os.path.join(OASIS_OUT, "all_people_ids.csv")
    if all(os.path.exists(p) for p in (vp, sp, ap, ip)):
        print(f"OASIS-1 cache already ready in {os.path.relpath(OASIS_OUT, PROJECT)}")
        return

    tab = pd.read_csv(OASIS_TAB)
    first = tab[(tab["mr_number"] == 1) & tab["cdr"].notna()].sort_values("session_id").reset_index(drop=True)
    vols, slices, anat = [], [], []
    for r in first.itertuples():
        v = np.asarray(nib.load(os.path.join(OASIS_SRC, r.masked_path)).dataobj, dtype=np.float32).squeeze()
        seg = np.asarray(nib.load(os.path.join(OASIS_SRC, r.fseg_path)).dataobj, dtype=np.float32).squeeze()
        vols.append(to_volume(v))
        slices.append(to_slices(v))
        for z in HEIGHTS:
            anat.append({
                "Session_ID": r.session_id,
                "z": z,
                "Brain_voxels": int((v[:, :, z] > 0).sum()),
                "Fluid_voxels": int((seg[:, :, z] == 1).sum()),
                "Grey_voxels": int((seg[:, :, z] == 2).sum()),
                "White_voxels": int((seg[:, :, z] == 3).sum()),
            })
    np.save(vp, np.stack(vols))
    np.save(sp, np.stack(slices))
    pd.DataFrame(anat).to_csv(ap, index=False)
    pd.DataFrame({"Session_ID": first["session_id"]}).to_csv(ip, index=False)
    print(f"Packed OASIS-1 cache: {len(first)} people")


def pack_nacc():
    os.makedirs(NACC_OUT, exist_ok=True)
    vp = os.path.join(NACC_OUT, "nacc_vol_2mm_uint8.npy")
    sp = os.path.join(NACC_OUT, "nacc_slices_7heights_uint8.npy")
    cp = os.path.join(NACC_OUT, "nacc_people.csv")
    if all(os.path.exists(p) for p in (vp, sp, cp)):
        print(f"NACC pooled cache already ready in {os.path.relpath(NACC_OUT, PROJECT)}")
        return

    ppl = E.people(0.25).reset_index(drop=True)
    n = len(ppl)
    vols = np.zeros((n, 69, 86, 73), dtype=np.uint8)
    slices = np.zeros((n, len(HEIGHTS), 208, 176), dtype=np.uint8)
    for i, r in enumerate(ppl.itertuples()):
        reg_path = os.path.join(NACC_T88, f"{r.NACCID}.nii.gz")
        v = np.asarray(nib.load(reg_path).dataobj, dtype=np.float32).squeeze()
        vols[i] = to_volume(v)
        slices[i] = to_slices(v)
        if (i + 1) % 1000 == 0 or i + 1 == n:
            print(f"  NACC packed: {i + 1:,} / {n:,}")
    np.save(vp, vols)
    np.save(sp, slices)
    cols = [c for c in ("NACCID", "Category", "CDRGLOB", "SOURCE", "FIELD_T", "NACCADC") if c in ppl.columns]
    ppl[cols].to_csv(cp, index=False)
    print(f"Packed NACC cache: {n:,} people")


def main():
    pack_oasis()
    pack_nacc()
    print("Done: pooled caches ready.")


if __name__ == "__main__":
    main()
