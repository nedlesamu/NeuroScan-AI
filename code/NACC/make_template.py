"""
Make the target brain for lining up NACC scans: the average of the OASIS-1 atlas-aligned brains
=================================================================================================
Every OASIS-1 *_t88_masked_gfc image is already in the same 176 x 208 x 176 grid (1 mm, atlas space), and the
Kaggle pictures are axial slices of that grid (slice 29 = z 99). Averaging the 416 first-visit (MR1) brains gives
a target in exactly that grid, so a NACC brain lined up to it can be cut at z 99 like the Kaggle pictures.

Each brain is divided by its own 99th percentile before averaging (OASIS brightness differs between people).
Orientation: the Analyze files carry none, so nibabel's default is used (x = right to left, y = back to front,
z = bottom to top); code/NACC/preprocess.py orientation-test checks y and z on real NACC scans.

Output (git-ignored): SAMPLE/NACC/work/template/oasis1_t88_mean.nii.gz, oasis1_t88_mask.nii.gz and oasis1_t88_head_mean.nii.gz
USAGE: .venv-nacc/bin/python code/NACC/make_template.py
"""
import glob
import os

import nibabel as nib
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "extracted", "OASIS1")
OUT = os.path.join(PROJECT, "SAMPLE", "NACC", "work", "template")

files = sorted(glob.glob(os.path.join(SRC, "OAS1_*_MR1", "*_t88_masked_gfc.img")))
assert len(files) == 416, len(files)
total, inside, affine = None, None, None
for f in files:
    img = nib.load(f)
    v = np.asarray(img.dataobj, dtype=np.float32).squeeze()
    assert v.shape == (176, 208, 176), v.shape
    v = np.clip(v, 0, None) / np.percentile(v[v > 0], 99)
    total = v if total is None else total + v
    inside = (v > 0).astype(np.float32) if inside is None else inside + (v > 0)
    affine = img.affine if affine is None else affine
mean = total / len(files)
mask = (inside / len(files)) >= 0.5
os.makedirs(OUT, exist_ok=True)
nib.save(nib.Nifti1Image(mean.astype(np.float32), affine), os.path.join(OUT, "oasis1_t88_mean.nii.gz"))
nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), os.path.join(OUT, "oasis1_t88_mask.nii.gz"))
# The same for the whole head (*_t88_gfc, not masked): the target for lining up NACC heads without skull removal
heads = sorted(glob.glob(os.path.join(SRC, "OAS1_*_MR1", "*_t88_gfc.img")))
heads = [f for f in heads if "masked" not in f]
assert len(heads) == 416, len(heads)
total_h = None
for f in heads:
    v = np.clip(np.asarray(nib.load(f).dataobj, dtype=np.float32).squeeze(), 0, None)
    v = v / np.percentile(v[mask], 99)          # scaled by the brain's brightness, like the brains above
    total_h = v if total_h is None else total_h + v
nib.save(nib.Nifti1Image((total_h / len(heads)).astype(np.float32), affine), os.path.join(OUT, "oasis1_t88_head_mean.nii.gz"))
print(f"{len(heads)} heads averaged")
print(f"{len(files)} brains averaged; mask {mask.sum() / 1000:.0f} mL; orientation {nib.aff2axcodes(affine)}; "
      f"voxel {np.round(np.abs(np.diag(affine)[:3]), 2)}")
