"""
Turn the NACC SCAN T1 scans into pictures made like the Kaggle (OASIS-1) slice-29 pictures
==========================================================================================
Run with the image-tools environment (.venv-nacc, Python 3.12), from the project folder:

  convert    zip of DICOM slices -> one 3D NIfTI file per person (dcm2niix), in SAMPLE/NACC/work/nifti/
  strip      skull removal with HD-BET (a neural network made for this; no test-time flipping),
             brain masks in SAMPLE/NACC/work/brain/
  register   inside the brain mask: brightness correction (N4, like OASIS's "gfc" step), then a 12-parameter
             (affine) alignment to the average OASIS-1 atlas brain (code/NACC/make_template.py), the same kind
             of alignment OASIS used for its t88 images. Then:
               - the aligned brain, 176 x 208 x 176 at 1 mm, in SAMPLE/NACC/work/t88/
               - the picture: axial slice z 99 (= Kaggle slice 29), rows = y, columns = x,
                 grey = round(255 x voxel / brightest voxel of the slice), saved as SAMPLE/NACC/pictures/<NACCID>.png
               - a quality number: correlation of the aligned brain with the OASIS average (1 = identical)
  all        the three steps in turn (each skips people already done, so it can be stopped and restarted)
  orientation-test   lines up 3 brains with the OASIS average and with the average flipped along x, y or z;
             the unflipped one should fit best (checks the orientation of the OASIS files)

Only people whose zip is completely downloaded (right size, from SAMPLE/NACC/scan_t1/manifest.csv) are processed.
Every file written here is NACC data and stays in the git-ignored SAMPLE/NACC/ folder.

USAGE:  .venv-nacc/bin/python code/NACC/preprocess.py convert|strip|register|all|orientation-test [--limit N] [--workers 6]
        [--part K --parts N]  split the strip step over N workers;  --loop is no longer used
The older NACC MRI set (SAMPLE/NACC/older_t1/, already NIfTI) is linked into work/nifti/ and handled the same way.
register also saves a second picture with the person's own brain outline (SAMPLE/NACC/pictures_own_mask/).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NACC = os.path.join(PROJECT, "SAMPLE", "NACC")
ZIPS = os.path.join(NACC, "scan_t1", "zips")
MANIFEST = os.path.join(NACC, "scan_t1", "manifest.csv")
WORK = os.path.join(NACC, "work")
NIFTI, BRAIN, T88 = (os.path.join(WORK, d) for d in ("nifti", "brain", "t88"))
PICTURES = os.path.join(NACC, "pictures")             # OASIS-style: aligned head x OASIS atlas mask
PICTURES_OWN = os.path.join(NACC, "pictures_own_mask")  # check: aligned brain, own HD-BET mask
TEMPLATE = os.path.join(WORK, "template", "oasis1_t88_mean.nii.gz")
TEMPLATE_MASK = os.path.join(WORK, "template", "oasis1_t88_mask.nii.gz")
CONVERT_LOG = os.path.join(WORK, "convert_log.csv")
REGISTER_LOG = os.path.join(WORK, "register_log.csv")
DCM2NIIX = os.path.join(os.path.dirname(sys.executable), "dcm2niix")
SLICE_Z = 99            # Kaggle slice 29 = z index 99 of the OASIS-1 t88 grid (found by code/OASIS-1/match_kaggle_to_oasis1.py)


OLDER_MANIFEST = os.path.join(NACC, "older_t1", "manifest.csv")
OLDER_NIFTI = os.path.join(NACC, "older_t1", "nifti")


def ready_people(limit=None):
    """People of the SCAN manifest whose zip is completely downloaded, then people of the older NACC MRI set
    (code/NACC/download_older_t1.py) whose T1 NIfTI is downloaded (their file entry is None)."""
    man = pd.read_csv(MANIFEST, dtype={"LONIIMAGET1": str})
    ok = [r.NACCID for r in man.itertuples()
          if os.path.exists(p := os.path.join(ZIPS, r.FILE)) and os.path.getsize(p) == r.SIZE_BYTES]
    files = dict(zip(man["NACCID"], man["FILE"]))
    if os.path.exists(OLDER_MANIFEST):
        older = pd.read_csv(OLDER_MANIFEST, usecols=["NACCID"])["NACCID"]
        ok += [p for p in older if os.path.exists(os.path.join(OLDER_NIFTI, p + ".nii.gz"))]
        files.update({p: None for p in older})
    return ok[:limit] if limit else ok, files


def link_older(naccid):
    """Older-set people: their T1 is already NIfTI; link it into SAMPLE/NACC/work/nifti and log its shape."""
    import nibabel as nib
    src, out = os.path.join(OLDER_NIFTI, naccid + ".nii.gz"), os.path.join(NIFTI, naccid + ".nii.gz")
    row = {"NACCID": naccid, "ok": False, "source": "older"}
    try:
        img = nib.load(src)
        if len(img.shape) < 3 or min(img.shape[:3]) <= 20:
            row["error"] = f"not a 3D volume: {img.shape}"
            return row
        row.update(ok=True, shape="x".join(map(str, img.shape)),
                   voxel_mm="x".join(f"{z:.2f}" for z in img.header.get_zooms()[:3]),
                   axes="".join(nib.aff2axcodes(img.affine)))
        if row["axes"] == "RAS":
            os.symlink(src, out)
        else:   # turn to RAS like the SCAN files (only the storage order changes, not the image)
            nib.save(nib.as_closest_canonical(img), out + ".tmp.nii.gz")
            os.replace(out + ".tmp.nii.gz", out)
    except Exception as e:
        row["error"] = repr(e)[:200]
    return row


def failed_before(path, col):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    return set(d.loc[d[col].astype(str).isin(["False", "error"]) | d.get("error", pd.Series(dtype=str)).notna(), "NACCID"]) \
        if col in d.columns else set()


def append_log(path, rows):
    """Add rows to a log file; if the rows bring new columns, the whole file is rewritten with all columns."""
    if not rows:
        return
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        cols = list(pd.read_csv(path, nrows=0).columns)
        if [c for c in new.columns if c not in cols]:
            old = pd.read_csv(path)
            pd.concat([old, new], ignore_index=True).to_csv(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            return
        new.reindex(columns=cols).to_csv(path, mode="a", header=False, index=False)
    else:
        new.to_csv(path, index=False)


# ---------------------------------------------------------------- convert
def convert_one(naccid, zip_name):
    """DICOM zip -> SAMPLE/NACC/work/nifti/<NACCID>.nii.gz (the largest 3D volume dcm2niix makes)."""
    out = os.path.join(NIFTI, naccid + ".nii.gz")
    row = {"NACCID": naccid, "ok": False}
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        dcm, nii = os.path.join(tmp, "dcm"), os.path.join(tmp, "nii")
        os.makedirs(nii)
        with zipfile.ZipFile(os.path.join(ZIPS, zip_name)) as z:
            members = [m for m in z.infolist() if not m.is_dir()]
            row["dicom_files"] = len(members)
            for m in members:   # extract by base name only, so no path in the zip can point outside tmp
                name = os.path.basename(m.filename)
                if name:
                    os.makedirs(dcm, exist_ok=True)
                    with z.open(m) as src, open(os.path.join(dcm, f"{len(os.listdir(dcm))}_{name}"), "wb") as dst:
                        shutil.copyfileobj(src, dst)
        r = subprocess.run([DCM2NIIX, "-z", "y", "-b", "y", "-ba", "y", "-f", "%s_%d", "-o", nii, dcm],
                           capture_output=True, text=True)
        import nibabel as nib
        best, best_n = None, 0
        for f in glob.glob(os.path.join(nii, "*.nii.gz")):
            shape = nib.load(f).shape
            n = int(np.prod(shape[:3])) if len(shape) >= 3 and min(shape[:3]) > 20 else 0
            if n > best_n:
                best, best_n = f, n
        row["volumes_made"] = len(glob.glob(os.path.join(nii, "*.nii.gz")))
        if best is None:
            row["error"] = (r.stderr or r.stdout)[-200:].replace("\n", " ")
            return row
        img = nib.load(best)
        row.update(ok=True, shape="x".join(map(str, img.shape)),
                   voxel_mm="x".join(f"{z:.2f}" for z in img.header.get_zooms()[:3]),
                   axes="".join(nib.aff2axcodes(img.affine)))
        js = best.replace(".nii.gz", ".json")
        if os.path.exists(js):
            meta = json.load(open(js))
            for k in ["Manufacturer", "ManufacturersModelName", "MagneticFieldStrength", "MRAcquisitionType",
                      "SliceThickness", "RepetitionTime", "EchoTime", "InversionTime", "FlipAngle"]:
                row[k] = meta.get(k)
        shutil.move(best, out)
    return row


def convert(people, files, workers):
    os.makedirs(NIFTI, exist_ok=True)
    bad = failed_before(CONVERT_LOG, "ok")
    todo = [p for p in people if not os.path.exists(os.path.join(NIFTI, p + ".nii.gz")) and p not in bad]
    print(f"convert: {len(people) - len(todo)} done or failed before, {len(todo)} to do", flush=True)
    older = [p for p in todo if files.get(p) is None]
    append_log(CONVERT_LOG, [link_older(p) for p in older])
    todo = [p for p in todo if files.get(p) is not None]
    t, broken = time.time(), False
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(convert_one, p, files[p]): p for p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                row = f.result()
            except BrokenProcessPool:     # a worker died: not the person's fault, retry on the next pass
                broken = True
                continue
            except Exception as e:
                row = {"NACCID": futs[f], "ok": False, "error": repr(e)[:200]}
            append_log(CONVERT_LOG, [row])           # one row per person, as soon as the person is done
            if i % 100 == 0:
                print(f"  convert {i}/{len(todo)}  {(time.time() - t) / i:.1f} s each", flush=True)
    if broken:
        print("convert: a worker process died; unfinished people are retried by the next pass", flush=True)
    return len(todo) + len(older)


# ---------------------------------------------------------------- strip
def strip(people, batch=40, part=0, parts=1):
    import torch
    import HD_BET.checkpoint_download as hd_dl
    import HD_BET.hd_bet_prediction as hd_pred
    from HD_BET.hd_bet_prediction import get_hdbet_predictor
    params = os.path.join(WORK, "hd-bet_params", "release_2.0.0")    # keep HD-BET's model inside the project
    hd_dl.folder_with_parameter_files = hd_pred.folder_with_parameter_files = params
    hd_dl.maybe_download_parameters()
    os.makedirs(BRAIN, exist_ok=True)
    bad = set(pd.read_csv(os.path.join(WORK, "strip_failed.csv"))["NACCID"]) \
        if os.path.exists(os.path.join(WORK, "strip_failed.csv")) else set()
    todo = [p for p in people if os.path.exists(os.path.join(NIFTI, p + ".nii.gz"))
            and not os.path.exists(os.path.join(BRAIN, p + "_mask.nii.gz")) and p not in bad
            and int(p[4:]) % parts == part]          # several strip workers can share the people
    print(f"strip (part {part} of {parts}): {len(todo)} to do", flush=True)
    if not todo:
        return 0
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    predictor = get_hdbet_predictor(use_tta=False, device=device, verbose=False)
    predictor.tile_step_size = 1.0   # 1.6x faster than 0.5; masks agree with 0.5 (Dice 0.998 on 6 test scans)
    t = time.time()
    for s in range(0, len(todo), batch):
        part = todo[s:s + batch]
        tmp_out = [os.path.join(BRAIN, p + "_tmp.nii.gz") for p in part]
        predictor.predict_from_files([[os.path.join(NIFTI, p + ".nii.gz")] for p in part], tmp_out,
                                     save_probabilities=False, overwrite=True, num_processes_preprocessing=6,
                                     num_processes_segmentation_export=6, folder_with_segs_from_prev_stage=None,
                                     num_parts=1, part_id=0)
        for p, f in zip(part, tmp_out):
            if os.path.exists(f):
                os.replace(f, os.path.join(BRAIN, p + "_mask.nii.gz"))
        for j in ("dataset.json", "plans.json", "predict_from_raw_data_args.json"):
            if os.path.exists(os.path.join(BRAIN, j)):
                os.remove(os.path.join(BRAIN, j))
        n = s + len(part)
        print(f"  strip {n}/{len(todo)}  {(time.time() - t) / n:.1f} s each", flush=True)
        missing = [p for p in part if not os.path.exists(os.path.join(BRAIN, p + "_mask.nii.gz"))]
        if missing:   # mark so they are not retried forever
            append_log(os.path.join(WORK, "strip_failed.csv"), [{"NACCID": p} for p in missing])
    return len(todo)


# ---------------------------------------------------------------- register
def register_one(naccid, flip=None, test=False):
    """N4 + affine to the OASIS average; writes the aligned brain and the picture. Returns a log row."""
    import ants
    from PIL import Image
    fixed = ants.image_read(TEMPLATE)
    tmask = ants.image_read(TEMPLATE_MASK)
    if flip is not None:   # orientation test only: flip the target's array along one axis
        fixed = ants.from_numpy(np.flip(fixed.numpy(), axis=flip).copy(), origin=fixed.origin,
                                spacing=fixed.spacing, direction=fixed.direction)
        tmask = ants.from_numpy(np.flip(tmask.numpy(), axis=flip).copy(), origin=tmask.origin,
                                spacing=tmask.spacing, direction=tmask.direction)
    img = ants.image_read(os.path.join(NIFTI, naccid + ".nii.gz"))
    if img.dimension > 3:
        img = ants.slice_image(img, axis=3, idx=0)
    a = img.numpy()
    shifted = bool(a.min() < -1000 or (a < 0).mean() > 0.5)
    if shifted:   # some Philips scans come out of dcm2niix with the background at a large negative number;
        img = img - float(a.min())   # the image is a straight shift of the true one, so move the background to 0
    mask = ants.image_read(os.path.join(BRAIN, naccid + "_mask.nii.gz"))
    mask = ants.threshold_image(mask, 0.5, 1e9)
    img = ants.n4_bias_field_correction(img, mask=mask, shrink_factor=4)
    brain = img * mask
    reg = ants.registration(fixed, brain, type_of_transform="Affine", random_seed=1)
    warped = ants.apply_transforms(fixed, brain, reg["fwdtransforms"], interpolator="linear")
    w = np.clip(warped.numpy(), 0, None)
    f, m = fixed.numpy(), tmask.numpy() > 0
    corr = float(np.corrcoef(w[m], f[m])[0, 1])
    row = {"NACCID": naccid, "corr_with_oasis_mean": round(corr, 4), "intensity_shifted": shifted,
           "brain_volume_ml": round(float(mask.numpy().sum() * np.prod(mask.spacing)) / 1000, 1),
           "aligned_brain_outside_oasis_mask": round(float((w[~m] > 0).sum() / max((w > 0).sum(), 1)), 4)}
    if test:
        return row
    aff = ants.read_transform(reg["fwdtransforms"][0])
    row["scale_determinant"] = round(float(abs(np.linalg.det(np.array(aff.parameters[:9]).reshape(3, 3)))), 3)
    # OASIS-1 made its t88_masked images by cutting the aligned head with ONE atlas mask, the same for everyone
    # (the brain area of slice z 99 is identical in all OASIS-1 people). The main NACC picture is made the same
    # way: aligned (brightness-corrected) head x OASIS mask. The second picture keeps only the person's own
    # brain (HD-BET mask) and is used as a check.
    head = np.clip(ants.apply_transforms(fixed, img, reg["fwdtransforms"], interpolator="linear").numpy(), 0, None)
    own = ants.apply_transforms(fixed, mask, reg["fwdtransforms"], interpolator="nearestNeighbor").numpy() > 0.5
    atlas_vol = head * m
    hi = np.percentile(head[own], 99.9)
    os.makedirs(T88, exist_ok=True)
    import nibabel as nib
    grid = nib.load(TEMPLATE)
    nib.save(nib.Nifti1Image(np.round(np.clip(atlas_vol / hi, 0, 3) * 1000).astype(np.int16), grid.affine),
             os.path.join(T88, naccid + ".nii.gz"))
    nib.save(nib.Nifti1Image(own.astype(np.uint8), grid.affine), os.path.join(T88, naccid + "_brainmask.nii.gz"))
    for folder, vol in ((PICTURES, atlas_vol), (PICTURES_OWN, w)):
        s = vol[:, :, SLICE_Z]
        pic = np.round(255 * s / s.max()).astype(np.uint8) if s.max() > 0 else np.zeros_like(s, np.uint8)
        os.makedirs(folder, exist_ok=True)
        Image.fromarray(pic.T).save(os.path.join(folder, naccid + ".png"))   # rows = y, columns = x
    s, o, mm = atlas_vol[:, :, SLICE_Z], own[:, :, SLICE_Z], m[:, :, SLICE_Z]
    row["slice_max_ratio_atlas_to_brain"] = round(float(s.max() / max(s[o].max(), 1e-6)), 3)
    row["slice_share_not_brain"] = round(float((mm & ~o).sum() / max(mm.sum(), 1)), 3)
    row["slice_not_brain_brightness"] = round(float(s[mm & ~o].mean() / max(s[o].mean(), 1e-6)), 3) if (mm & ~o).any() else 0
    return row


def register(people, workers):
    bad = failed_before(REGISTER_LOG, "error")
    logged = set(pd.read_csv(REGISTER_LOG)["NACCID"]) if os.path.exists(REGISTER_LOG) else set()
    # a picture without a row in the log counts as NOT done (a crash can leave one), so it is made again
    todo = [p for p in people if os.path.exists(os.path.join(BRAIN, p + "_mask.nii.gz"))
            and not (os.path.exists(os.path.join(PICTURES, p + ".png"))
                     and os.path.exists(os.path.join(PICTURES_OWN, p + ".png")) and p in logged) and p not in bad]
    print(f"register: {len(todo)} to do", flush=True)
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "2"
    t, broken = time.time(), False
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(register_one, p): p for p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                row = f.result()
            except BrokenProcessPool:     # a worker died (crash, out of memory): not the person's fault, retry later
                broken = True
                continue
            except Exception as e:
                row = {"NACCID": futs[f], "error": repr(e)[:200]}
            append_log(REGISTER_LOG, [row])          # one row per person, as soon as the person is done
            if i % 50 == 0:
                print(f"  register {i}/{len(todo)}  {(time.time() - t) / i:.1f} s each", flush=True)
    if broken:
        print("register: a worker process died; the people not finished were NOT marked as failed and are retried "
              "by the next pass", flush=True)
    return len(todo)


def orientation_test(people):
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "4"
    for p in people[:3]:
        res = {name: register_one(p, flip, test=True)["corr_with_oasis_mean"]
               for name, flip in [("as is", None), ("x flipped", 0), ("y flipped", 1), ("z flipped", 2)]}
        print("brain", people.index(p) + 1, res, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["convert", "strip", "register", "all", "orientation-test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--part", type=int, default=0, help="strip: this worker's share (0 .. parts-1)")
    ap.add_argument("--parts", type=int, default=1, help="strip: number of strip workers")
    ap.add_argument("--loop", action="store_true", help="repeat until every manifest person is done and no "
                                                         "download is running (for the long overnight run)")
    a = ap.parse_args()
    while a.loop:
        downloading = subprocess.run(["pgrep", "-f", "download_(scan|older)_t1.py download"], capture_output=True).stdout
        people, files = ready_people(a.limit)
        work = 0
        if a.step in ("convert", "all"):
            work += convert(people, files, a.workers)
        if a.step in ("strip", "all"):
            work += strip(people, part=a.part, parts=a.parts)
        if a.step in ("register", "all"):
            work += register(people, a.workers)
        others = subprocess.run(["pgrep", "-f", "preprocess.py (convert|strip|all)"], capture_output=True).stdout
        if not downloading and not work and (a.step != "register" or not others):
            print("loop: nothing left to do", flush=True)
            sys.exit(0)
        if not work:
            time.sleep(60)
    people, files = ready_people(a.limit)
    print(f"{len(people)} people with a complete zip", flush=True)
    if a.step in ("convert", "all"):
        convert(people, files, a.workers)
    if a.step in ("strip", "all"):
        strip(people, part=a.part, parts=a.parts)
    if a.step in ("register", "all"):
        register(people, a.workers)
    if a.step == "orientation-test":
        orientation_test(people)
