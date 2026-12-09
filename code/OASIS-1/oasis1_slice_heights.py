"""
OASIS-1, all 235 people with a CDR score: which slice height works best? (7 heights, z 59 to z 119)
====================================================================================================
(Added 2026-11-25. Rules from that day: healthy vs dementia = CDR 0 vs CDR 0.5 or more (very mild counts as dementia);
OASIS-1 = all 235 people with a CDR score, one session each, never the 200 Kaggle-matched people.)

People: OASIS-1 (SAMPLE/OASIS-1/tables/oasis1_sessions.csv: 436 sessions of 416 people); the first session (MR1) of every
person with a CDR score: 235 people, CDR 0 / 0.5 / 1 / 2 = NonDemented 135 / VeryMildDemented 70 / MildDemented 28 /
ModerateDemented 2 (the same people as code/OASIS-1/oasis1_all_3d_test.py).
Splits: exactly those of oasis1_all_3d_test.py: 7 trials, seeds 42-294, within each stage 20% (at least 1) to test (step 1's
rule, combo_test.py's trial_split()); inside training, 20% of each stage held back for validation (validation_people()).
Both questions use the same training, validation and test people, and every height uses the same people too (paired).
Checked: no person in both training and test.
Pictures: axial slice z = 59, 69, 79, 89, 99, 109, 119 (every 10 mm; z 99 = the project's slice 29) of each person's
*_t88_masked_gfc scan, cut with the rule that matched the Kaggle pictures (no flips, grey = round(255 x voxel / brightest
voxel of that slice)), as in oasis1_all_3d_test.py.
Network: combo_test.py's slice arm, read from its text at run time and used unchanged (Net2D, arm_net): ResNet-18 with
ImageNet weights, 128 x 128, Adam 1e-4, batch 32, class-weighted loss, up to 10 epochs, the epoch with the lowest
5-epoch-average validation loss. CPU. Check: z 99, 4 stages must give exactly the answers of oasis1_all_3d_test.py's
2d_z99 runs (same people, seed and code).
Questions: Q2 = healthy (CDR 0) vs dementia (CDR 0.5 or more; nobody left out); Q4 = the 4 stages.
Scores on the test people: balanced accuracy (highest score wins) and AUC (Q2: P(dementia); Q4: the mean of the 4
one-stage-against-the-rest AUCs); for each height, the trials in which it beat z 99.
Anatomy: brain voxels per slice (the OASIS mask) and the tissue in it (OASIS's own *_fseg grey / white / fluid labels),
mean over the 235 people; a picture of the average brain at each height with the 7 heights marked on the midline
(average_brain_7_heights.png).
Output: SAMPLE/OASIS-1/vol3d/all_people_slices_* (git-ignored) and SAMPLE/OASIS-1/runs/slice_heights_all_people/
(runs/, summary_by_trial.csv, summary_by_height.csv, slice_anatomy.csv, average_brain_7_heights.png, log.txt).
USAGE: .venv/bin/python code/OASIS-1/oasis1_slice_heights.py [--smoke]     (resumable: finished runs are skipped)
"""
import argparse
import ast
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import models, transforms  # noqa: E402

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "KAGGLE"))
import common  # noqa: E402
from common import BATCH_SIZE, CATEGORIES, FOLDER_TO_INDEX, IMAGE_SIZE, LEARNING_RATE  # noqa: E402
from step2_train_and_test import TRANSFORM  # noqa: E402  (the project's picture normalization)

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="1 trial, 5 epochs, separate output folder (logic test only)")
ARGS = ap.parse_args()

PROJECT = common.PROJECT_DIR
OASIS_SRC = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "extracted", "OASIS1")
CACHE = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "vol3d")
OUT = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "runs", "slice_heights_all_people" + ("_smoke" if ARGS.smoke else ""))
REF3D = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "runs", "whole_brain_3D_all_people", "runs")
SESSIONS = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "oasis1_sessions.csv")
HEIGHTS = (59, 69, 79, 89, 99, 109, 119)
TRIALS = range(1, 2) if ARGS.smoke else range(1, 8)
QUESTIONS = ["Q2", "Q4"]
STAGE_OF_CDR = {0.0: "NonDemented", 0.5: "VeryMildDemented", 1.0: "MildDemented", 2.0: "ModerateDemented"}

# ------------------------------------------------------------------ the NACC code, taken unchanged from combo_test.py
COMBO = os.path.join(CODE, "NACC", "combo_test.py")
TAKEN = ["validation_people", "auc", "bal", "metrics", "Net2D", "Items", "outputs", "arm_net", "order_rows", "trial_split"]
_tree = ast.parse(open(COMBO).read())
_nodes = [n for n in _tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in TAKEN]
assert sorted(n.name for n in _nodes) == sorted(TAKEN), "combo_test.py no longer has all the pieces"
exec(compile(ast.Module(body=_nodes, type_ignores=[]), COMBO, "exec"))   # defines the names in TAKEN, exactly as written there
MAX_EPOCHS = {"2d": 5 if ARGS.smoke else 10, "3d": 20}                       # combo_test.py's values
CLASS_NUM = {c: i + 1 for i, c in enumerate(CATEGORIES)}                      # = combo_test.py's (used by order_rows)
Q = {"Q4": {"name": "4 stages", "label": lambda c: FOLDER_TO_INDEX[c], "K": 4,
            "classes": {v: k for k, v in FOLDER_TO_INDEX.items()}, "keep": lambda c: True},
     "Q2": {"name": "healthy vs dementia (CDR 0 vs CDR >= 0.5)", "K": 2,
            "label": lambda c: 0 if c == "NonDemented" else 1, "classes": {0: "Healthy", 1: "Dementia"},
            "keep": lambda c: True}}                                          # CDR 0.5 counts as dementia (rule of 2026-11-25)

os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(msg):
    s = f"[{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# ------------------------------------------------------------------ people (as in oasis1_all_3d_test.py)
S = pd.read_csv(SESSIONS)
assert len(S) == 436 and S["subject_id"].nunique() == 416
first = S[S["mr_number"] == 1]
assert len(first) == 416 and first["subject_id"].is_unique
PEOPLE = first[first["cdr"].notna()].copy()
PEOPLE["Category"] = PEOPLE["cdr"].map(STAGE_OF_CDR)
assert PEOPLE["Category"].notna().all() and len(PEOPLE) == 235
PEOPLE = PEOPLE.rename(columns={"subject_id": "Person", "session_id": "Session_ID"}).reset_index(drop=True)
BASE = PEOPLE[["Category", "Person", "Session_ID"]]
log("people: " + ", ".join(f"{c} {int((PEOPLE['Category'] == c).sum())}" for c in CATEGORIES) + f" (total {len(PEOPLE)})")


# ------------------------------------------------------------------ pictures and anatomy
def load(rel):
    v = np.asarray(nib.load(os.path.join(OASIS_SRC, rel)).dataobj, dtype=np.float32).squeeze()
    assert v.shape == (176, 208, 176), v.shape
    return v


def to_slice(v, z):
    """match_kaggle_to_oasis1.py's rule: axial slice z as [row = y, column = x], no flips, grey by the slice's maximum."""
    s = v[:, :, z].T
    return np.round(255.0 * s / max(float(s.max()), 1.0)).astype(np.uint8)


def make_cache():
    sp, ap_, ip = (os.path.join(CACHE, f) for f in ("all_people_slices_7heights_uint8.npy", "all_people_slices_anatomy.csv",
                                                     "all_people_slices_ids.csv"))
    if not os.path.exists(ip):
        os.makedirs(CACHE, exist_ok=True)
        sessions = sorted(PEOPLE["Session_ID"])
        rows_by = PEOPLE.set_index("Session_ID")
        arr = np.zeros((len(sessions), len(HEIGHTS), 208, 176), np.uint8)
        anat, mean_vol = [], np.zeros((176, 208, 176), np.float64)
        for i, s in enumerate(sessions):
            v, seg = load(rows_by.loc[s, "masked_path"]), load(rows_by.loc[s, "fseg_path"])
            mean_vol += v / max(float(np.percentile(v[v > 0], 99.5)), 1.0)
            for j, z in enumerate(HEIGHTS):
                arr[i, j] = to_slice(v, z)
                anat.append({"Session_ID": s, "z": z, "Brain_voxels": int((v[:, :, z] > 0).sum()),
                             **{f"{k}_voxels": int((seg[:, :, z] == lab).sum()) for k, lab in
                                (("Fluid", 1), ("Grey", 2), ("White", 3))}})
        np.save(sp, arr)
        np.save(os.path.join(CACHE, "all_people_mean_brain.npy"), (mean_vol / len(sessions)).astype(np.float32))
        pd.DataFrame(anat).to_csv(ap_, index=False)
        pd.DataFrame({"Session_ID": sessions}).to_csv(ip, index=False)
    arr = np.load(sp)
    pos = {s: i for i, s in enumerate(pd.read_csv(ip)["Session_ID"])}
    assert set(pos) == set(PEOPLE["Session_ID"])
    return arr, pos, pd.read_csv(ap_), np.load(os.path.join(CACHE, "all_people_mean_brain.npy"))


SLICES, POS, ANAT, MEAN = make_cache()
log(f"pictures: {SLICES.shape} (people, heights, rows, columns)")


def inputs(kind, rows):
    """combo_test.py's inputs() for a slice arm, with the OASIS-1 pictures of height z."""
    j = HEIGHTS.index(int(kind.split("_z")[1]))
    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    return [resize(Image.fromarray(SLICES[POS[s], j]).convert("RGB")) for s in rows["Session_ID"]], TRANSFORM


# ------------------------------------------------------------------ runs
def groups(q, trial):
    seed = 42 * trial
    split = trial_split(seed)  # noqa: F821 (from combo_test.py)
    assert len(split) == len(PEOPLE)
    assert not set(split.loc[split["Split"] == "train", "Person"]) & set(split.loc[split["Split"] == "test", "Person"])
    d = split[split["Category"].map(Q[q]["keep"])].copy()
    d["y"] = d["Category"].map(Q[q]["label"])
    tr, te = d[d["Split"] == "train"].reset_index(drop=True), d[d["Split"] == "test"].reset_index(drop=True)
    held = validation_people(tr, seed)  # noqa: F821 (from combo_test.py)
    fit, val = tr[~held].reset_index(drop=True), tr[held].reset_index(drop=True)
    assert not set(fit["Person"]) & set(val["Person"]) and not set(tr["Person"]) & set(te["Person"])
    return fit, val, te, seed


def do(trial, q, z):
    arm = f"2d_z{z}"
    d = os.path.join(OUT, "runs", f"trial_{trial}", q, arm)
    if os.path.exists(os.path.join(d, "result.json")):
        return
    fit, val, te, seed = groups(q, trial)
    t0 = time.time()
    m, c, preds, vpreds = arm_net(q, fit, val, te, arm, seed)  # noqa: F821 (from combo_test.py)
    os.makedirs(d, exist_ok=True)
    c.to_csv(os.path.join(d, "curve.csv"), index=False)
    preds.to_csv(os.path.join(d, "test_predictions.csv"), index=False)
    vpreds.to_csv(os.path.join(d, "val_predictions.csv"), index=False)
    json.dump({"Trial": trial, "Question": q, "Height_z": z, "Seed": seed, "Fit_people": len(fit), "Validation_people": len(val),
               "Test_people": len(te), "Minutes": round((time.time() - t0) / 60, 1), **m},
              open(os.path.join(d, "result.json"), "w"), indent=1)
    log(f"RESULT trial {trial} / {q} / z {z}: {len(fit)} fit, {len(val)} validation, {len(te)} test people; balanced "
        f"{m['Balanced_Accuracy']:.1%}" + (f", AUC {m['AUC']:.3f}" if "AUC" in m else "") + f", epoch {m['Chosen_epoch']}")


def macro_auc(t):
    names = [Q["Q4"]["classes"][k] for k in range(4)]
    return float(np.mean([auc((t["True_class"] == n).astype(int).to_numpy(), t[n].to_numpy())  # noqa: F821
                          for n in names if 0 < (t["True_class"] == n).sum() < len(t)]))


def check_z99():
    diffs = []
    for t in TRIALS:
        a = pd.read_csv(os.path.join(OUT, "runs", f"trial_{t}", "Q4", "2d_z99", "test_predictions.csv"))
        b = pd.read_csv(os.path.join(REF3D, f"trial_{t}", "Q4", "2d_z99", "test_predictions.csv"))
        cols = [Q["Q4"]["classes"][k] for k in range(4)]
        assert a["Person"].equals(b["Person"]), "different test people than the 3D run"
        diffs.append(float(np.abs(a[cols].to_numpy() - b[cols].to_numpy()).max()))
    log(f"CHECK z 99 / 4 stages against oasis1_all_3d_test.py's slice-29 runs: same test people in every trial; largest "
        f"difference {max(diffs):.2e} -> {'PASS' if max(diffs) == 0 else 'FAIL (same people, but not the same answers)'}")


# ------------------------------------------------------------------ report
def report():
    rows = []
    for t in TRIALS:
        for q in QUESTIONS:
            for z in HEIGHTS:
                d = os.path.join(OUT, "runs", f"trial_{t}", q, f"2d_z{z}")
                j = json.load(open(os.path.join(d, "result.json")))
                tp = pd.read_csv(os.path.join(d, "test_predictions.csv"))
                rows.append({"Trial": t, "Seed": 42 * t, "Question": q, "z": z, "Balanced": j["Balanced_Accuracy"],
                             "AUC": j["AUC"] if q == "Q2" else macro_auc(tp), "Epoch": j["Chosen_epoch"]})
    bt = pd.DataFrame(rows)
    bt.to_csv(os.path.join(OUT, "summary_by_trial.csv"), index=False)
    out = []
    for q in QUESTIONS:
        w = bt[bt["Question"] == q]
        ref = w[w["z"] == 99].set_index("Trial")
        for z in HEIGHTS:
            x = w[w["z"] == z].set_index("Trial")
            r = {"Question": q, "z": z, "Trials": len(x)}
            for s in ("Balanced", "AUC"):
                r[f"{s}_mean"], r[f"{s}_SD"] = x[s].mean(), x[s].std()
                if z != 99:
                    dlt = x[s] - ref.loc[x.index, s]
                    r[f"{s}_beat_z99"], r[f"{s}_tied_z99"] = int((dlt > 1e-12).sum()), int((dlt.abs() <= 1e-12).sum())
            out.append(r)
    sh = pd.DataFrame(out)
    sh.to_csv(os.path.join(OUT, "summary_by_height.csv"), index=False)
    a = ANAT.groupby("z")[["Brain_voxels", "Fluid_voxels", "Grey_voxels", "White_voxels"]].agg(["mean", "min", "max"])
    a.columns = [f"{c}_{s}" for c, s in a.columns]
    a.to_csv(os.path.join(OUT, "slice_anatomy.csv"))
    a.to_csv(os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "slice_anatomy.csv"))
    pd.set_option("display.width", 250)
    log("by height (mean over trials):\n" + sh.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log("anatomy (voxels per slice, mean over people):\n" + a[[c for c in a.columns if c.endswith("_mean")]].round(0).to_string())


def figure():
    """The average brain of the 235 people at the 7 heights, and the midline (sagittal) with the 7 heights marked."""
    fig, ax = plt.subplots(1, 8, figsize=(24, 4.2), gridspec_kw={"width_ratios": [1.25] + [1] * 7})
    mid = MEAN[88, :, :].T                                     # x = 88: midline; rows = z, columns = y
    ax[0].imshow(mid, cmap="gray", origin="lower")
    for z in HEIGHTS:
        ax[0].axhline(z, color="tab:orange", lw=1)
        ax[0].text(2, z + 1.5, f"z {z}", color="tab:orange", fontsize=8)
    ax[0].set_title("Midline (side view), front at right")
    for k, z in enumerate(HEIGHTS):
        ax[k + 1].imshow(MEAN[:, :, z].T, cmap="gray")
        ax[k + 1].set_title(f"z {z}" + (" (slice 29)" if z == 99 else ""))
    for a in ax:
        a.axis("off")
    fig.suptitle("Average OASIS-1 brain of the 235 people, axial slices at the 7 heights (same orientation as the pictures)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "average_brain_7_heights.png"), dpi=110)
    plt.close(fig)


def main():
    log(f"OASIS-1 slice heights: CPU {torch.get_num_threads()} threads; output {OUT}")
    figure()
    for t in TRIALS:
        for q in QUESTIONS:
            for z in HEIGHTS:
                do(t, q, z)
    check_z99()
    report()
    log("Done")


if __name__ == "__main__":
    main()
