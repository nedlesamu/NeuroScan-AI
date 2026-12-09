"""
All OASIS-1 people: the NACC whole-brain 3D network against the slice-29 ResNet-18, trained on the same people and splits
========================================================================================================================
(Added 2026-11-25. Follows code/OASIS-1/oasis1_3d_test.py, which used only the 200 Kaggle people. Nothing in the project's other
results, workbook, splits or checkpoints is read for training or changed.)

People: OASIS-1 (SAMPLE/OASIS-1/tables/oasis1_sessions.csv: 436 sessions of 416 people). One session per person (the first, MR1;
the 20 second sessions are repeat scans), and only people with a CDR score: 235 people (CDR 0 / 0.5 / 1 / 2 = stages
NonDemented / VeryMildDemented / MildDemented / ModerateDemented).
Splits: 7 trials, seeds 42-294 (trial x 42): within each stage, people sorted by subject ID, 20% (at least 1) to test, the rest
to training: step 1's rule, taken from combo_test.py's trial_split() (checked at start: on the 200 Kaggle people it gives
exactly the pilot's 7 split files). The two Kaggle checks run only when SAMPLE/OASIS-1/tables/kaggle_to_oasis1_mapping.csv
is there; without it they are skipped and the results are the same. Checked in every run: no person in both training and test.
Models: the code is read from code/NACC/combo_test.py at run time and used as written (Net2D, Net3D, arm_net,
validation_people, metrics, trial_split, order_rows), so all arms of a trial have the same training, validation and test
people: 20% of each stage's training people held back for validation, the epoch with the lowest 5-epoch-average validation loss
(up to 10 epochs for the slice, 20 for 3D), CPU.
  2d_z99      slice 29 (= height z 99 of the OASIS-1 atlas brain), ResNet-18 with ImageNet weights, 128 x 128, Adam 1e-4,
              batch 32 (combo_test.py's slice arm, i.e. the project's slice network). The picture is cut from the person's
              *_t88_masked_gfc scan with the rule found in code/OASIS-1/match_kaggle_to_oasis1.py: axial slice z 99, no flips,
              grey = round(255 x voxel / brightest voxel of the slice). Check at start: for the 200 Kaggle people it is
              compared with the Kaggle slice-29 JPEG (grey-level difference, RMSE).
  3d          the whole brain (code/NACC/make_volumes.py's recipe: OASIS brain box, 2 mm, 69 x 86 x 73), 3D network from
              scratch, Adam 1e-3, batch 8
  3d_lr1e-4   the same with Adam 1e-4 (the NACC main-result version)
Questions: Q2 = healthy (CDR 0) vs dementia (CDR 1-2), very mild left out; Q4 = the 4 stages.
Scores on the test people: balanced accuracy (usual cut-off: highest score wins) and AUC (Q2: P(dementia); Q4: the mean of the
4 one-stage-against-the-rest AUCs). Q2 also: balanced accuracy with the yes/no cut-off chosen on the validation people (rule of
code/NACC/combo_findings.py).
Output: SAMPLE/OASIS-1/vol3d/all_people_* (volumes, git-ignored) and SAMPLE/OASIS-1/runs/whole_brain_3D_all_people/
(runs/, summary_by_trial.csv, people_by_stage.csv, log.txt).
--cdr05 (added 2026-11-25): healthy vs dementia only, with CDR 0.5 counted as dementia (CDR 0 vs CDR 0.5 or more, nobody left
out; the rule since that day); same people, splits, seeds and models; output SAMPLE/OASIS-1/runs/whole_brain_3D_all_people_cdr05/.
USAGE: .venv/bin/python code/OASIS-1/oasis1_all_3d_test.py [--smoke] [--cdr05]     (resumable: finished runs are skipped)
"""
import argparse
import ast
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "KAGGLE"))
sys.path.insert(0, os.path.join(CODE, "NACC"))
import common  # noqa: E402
import make_volumes as MV  # noqa: E402  (only its crop box is used; importing it runs nothing)
from common import (BATCH_SIZE, CATEGORIES, DATASET_DIR, FOLDER_TO_INDEX, IMAGE_SIZE, LEARNING_RATE,  # noqa: E402
                    SPLITS_DIR)
from step2_train_and_test import TRANSFORM  # noqa: E402  (the project's picture normalization)

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="2 trials, 5 epochs, separate output folder (logic test only)")
ap.add_argument("--cdr05", action="store_true", help="healthy vs dementia only, with CDR 0.5 counted as dementia (rule of "
                "2026-11-25); output in whole_brain_3D_all_people_cdr05")
ARGS = ap.parse_args()

PROJECT = common.PROJECT_DIR
OASIS_SRC = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "extracted", "OASIS1")
VOL_DIR = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "vol3d")
OUT = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "runs", "whole_brain_3D_all_people" + ("_cdr05" if ARGS.cdr05 else "")
                   + ("_smoke" if ARGS.smoke else ""))
SESSIONS = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "oasis1_sessions.csv")
MAPPING = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "kaggle_to_oasis1_mapping.csv")
TRIALS = range(1, 3) if ARGS.smoke else range(1, 8)
ARMS = ["2d_z99", "3d", "3d_lr1e-4"]
QUESTIONS = ["Q2"] if ARGS.cdr05 else ["Q2", "Q4"]
SLICE_Z = 99
STAGE_OF_CDR = {0.0: "NonDemented", 0.5: "VeryMildDemented", 1.0: "MildDemented", 2.0: "ModerateDemented"}

# ------------------------------------------------------------------ the NACC code, taken unchanged from combo_test.py
COMBO = os.path.join(CODE, "NACC", "combo_test.py")
TAKEN = ["validation_people", "auc", "bal", "metrics", "Net2D", "Net3D", "Items", "outputs", "arm_net", "order_rows",
         "trial_split"]
_tree = ast.parse(open(COMBO).read())
_nodes = [n for n in _tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in TAKEN]
assert sorted(n.name for n in _nodes) == sorted(TAKEN), "combo_test.py no longer has all the pieces"
exec(compile(ast.Module(body=_nodes, type_ignores=[]), COMBO, "exec"))   # defines the names in TAKEN, exactly as written there
MAX_EPOCHS = {"2d": 5 if ARGS.smoke else 10, "3d": 5 if ARGS.smoke else 20}   # combo_test.py's values
CLASS_NUM = {c: i + 1 for i, c in enumerate(CATEGORIES)}                      # = combo_test.py's (used by order_rows)
Q = {"Q4": {"name": "4 stages", "label": lambda c: FOLDER_TO_INDEX[c], "K": 4,
            "classes": {v: k for k, v in FOLDER_TO_INDEX.items()}, "keep": lambda c: True},
     "Q2": {"name": "healthy vs dementia (CDR 0 vs CDR >= 1)", "K": 2,
            "label": lambda c: 0 if c == "NonDemented" else 1, "classes": {0: "Healthy", 1: "Dementia"},
            "keep": lambda c: c != "VeryMildDemented"}}                     # = combo_test.py's Q
if ARGS.cdr05:   # CDR 0 vs CDR 0.5 or more: nobody is left out
    Q["Q2"].update(name="healthy vs dementia (CDR 0 vs CDR >= 0.5)", keep=lambda c: True)

os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(msg):
    s = f"[{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# ------------------------------------------------------------------ people
S = pd.read_csv(SESSIONS)
assert len(S) == 436 and S["subject_id"].nunique() == 416
first = S[S["mr_number"] == 1]
assert len(first) == 416 and first["subject_id"].is_unique, "not exactly one first session per person"
PEOPLE = first[first["cdr"].notna()].copy()
PEOPLE["Category"] = PEOPLE["cdr"].map(STAGE_OF_CDR)
assert PEOPLE["Category"].notna().all()
PEOPLE = PEOPLE.rename(columns={"subject_id": "Person", "session_id": "Session_ID"})[
    ["Category", "Person", "Session_ID", "cdr", "age", "masked_path"]].reset_index(drop=True)
counts = PEOPLE.groupby("Category").agg(People=("Person", "size"), CDR=("cdr", "first"), Age_min=("age", "min"),
                                        Age_max=("age", "max")).reindex(CATEGORIES)
counts.to_csv(os.path.join(OUT, "people_by_stage.csv"))
kag = pd.read_csv(MAPPING) if os.path.exists(MAPPING) else None   # made by match_kaggle_to_oasis1.py (project copy only)
log(f"people: {len(PEOPLE)} of 416 OASIS-1 people have a CDR score (first session each); by stage: "
    + ", ".join(f"{c} {int(n)}" for c, n in counts["People"].items())
    + (f"; {PEOPLE['Person'].isin(kag['Subject_ID']).sum()} of them are the 200 Kaggle people" if kag is not None else ""))

# check: combo_test.py's trial_split() on the 200 Kaggle people gives the pilot's split files exactly
if kag is not None:
    BASE = kag.rename(columns={"Slice29_File": "File"})[["Category", "Person", "File"]]
    for t in range(1, 8):
        mine = trial_split(42 * t)[["Split", "Category", "Person", "File"]]  # noqa: F821
        pilot = pd.read_csv(os.path.join(SPLITS_DIR, f"trial_{t}_split.csv"))[["Split", "Category", "Person", "File"]]
        assert mine.equals(pilot), f"trial_split() does not give the pilot's trial {t} split"
    log("CHECK split rule: on the 200 Kaggle people it reproduces the pilot's 7 split files exactly -> PASS")
else:
    log("no Kaggle-to-OASIS-1 mapping: the two checks against the Kaggle pilot are skipped")
BASE = PEOPLE[["Category", "Person", "Session_ID"]]


# ------------------------------------------------------------------ inputs: whole-brain volumes and slice 29
def masked(session):
    v = np.asarray(nib.load(os.path.join(OASIS_SRC, PEOPLE.set_index("Session_ID").loc[session, "masked_path"])).dataobj,
                   dtype=np.float32).squeeze()
    assert v.shape == (176, 208, 176), v.shape
    return v


def to_volume(v):
    """make_volumes.py's recipe."""
    v = v[MV.BOX].reshape(69, 2, 86, 2, 73, 2).mean((1, 3, 5))
    top = np.percentile(v[v > 0], 99.5)
    return np.clip(np.round(255 * v / top), 0, 255).astype(np.uint8)


def to_slice(v):
    """match_kaggle_to_oasis1.py's rule: axial slice z 99 as [row = y, column = x], no flips, grey by the slice's maximum."""
    s = v[:, :, SLICE_Z].T
    return np.round(255.0 * s / max(float(s.max()), 1.0)).astype(np.uint8)


def make_inputs():
    vp, sp, ip = (os.path.join(VOL_DIR, f) for f in ("all_people_vol_2mm_uint8.npy", "all_people_z99_uint8.npy",
                                                       "all_people_ids.csv"))
    if not os.path.exists(ip):
        os.makedirs(VOL_DIR, exist_ok=True)
        sessions = sorted(PEOPLE["Session_ID"])
        vols, slices = [], []
        for s in sessions:
            v = masked(s)
            vols.append(to_volume(v))
            slices.append(to_slice(v))
        np.save(vp, np.stack(vols))
        np.save(sp, np.stack(slices))
        pd.DataFrame({"Session_ID": sessions}).to_csv(ip, index=False)
    vol, sl = np.load(vp), np.load(sp)
    pos = {s: i for i, s in enumerate(pd.read_csv(ip)["Session_ID"])}
    assert set(pos) == set(PEOPLE["Session_ID"])
    log(f"inputs: volumes {vol.shape}, slices {sl.shape}")
    return vol, sl, pos


VOL, SLICE, POS = make_inputs()

# check: the slice-29 pictures cut here against the Kaggle slice-29 JPEGs of the same 200 people
if kag is not None:
    rm = []
    for r in kag.itertuples():
        k = np.asarray(Image.open(os.path.join(DATASET_DIR, r.Category, r.Slice29_File)).convert("L"), dtype=np.float32)
        rm.append(float(np.sqrt(((SLICE[POS[r.Session_ID]].astype(np.float32) - k) ** 2).mean())))
    rm = np.array(rm)
    log(f"CHECK slice 29 against the 200 Kaggle JPEGs: RMSE median {np.median(rm):.2f}, worst {rm.max():.2f} grey levels "
        f"(JPEG compression; a different slice gives ~20+) -> {'PASS' if rm.max() < 10 else 'FAIL'}")
    assert rm.max() < 10


def inputs(kind, rows):
    """combo_test.py's inputs(), with the OASIS-1 slices and volumes instead of the NACC ones."""
    if kind.startswith("2d"):
        assert kind == "2d_z99"
        resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        return [resize(Image.fromarray(SLICE[POS[s]]).convert("RGB")) for s in rows["Session_ID"]], TRANSFORM
    return [VOL[POS[s]] for s in rows["Session_ID"]], (lambda v: torch.from_numpy(v).float().div(255).unsqueeze(0))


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


def do(trial, q, arm):
    d = os.path.join(OUT, "runs", f"trial_{trial}", q, arm)
    if os.path.exists(os.path.join(d, "result.json")):
        log(f"trial {trial} / {q} / {arm}: already done, skipped")
        return
    fit, val, te, seed = groups(q, trial)
    log(f"trial {trial} / {q} ({Q[q]['name']}) / {arm}: seed {seed}; {len(fit)} fit, {len(val)} validation, {len(te)} test people")
    t0 = time.time()
    m, c, preds, vpreds = arm_net(q, fit, val, te, arm, seed)  # noqa: F821 (from combo_test.py)
    os.makedirs(d, exist_ok=True)
    c.to_csv(os.path.join(d, "curve.csv"), index=False)
    preds.to_csv(os.path.join(d, "test_predictions.csv"), index=False)
    vpreds.to_csv(os.path.join(d, "val_predictions.csv"), index=False)
    json.dump({"Trial": trial, "Question": q, "Arm": arm, "Seed": seed, "Fit_people": len(fit), "Validation_people": len(val),
               "Test_people": len(te), "Minutes": round((time.time() - t0) / 60, 1), **m},
              open(os.path.join(d, "result.json"), "w"), indent=1)
    log(f"  RESULT trial {trial} / {q} / {arm}: balanced accuracy {m['Balanced_Accuracy']:.1%}"
        + (f", AUC {m['AUC']:.3f}" if "AUC" in m else "") + f", epoch {m['Chosen_epoch']}, {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ report
def macro_auc(t):
    """Q4: the mean over the 4 stages of the AUC of that stage's score against all other test people."""
    names = [Q["Q4"]["classes"][k] for k in range(4)]
    return float(np.mean([auc((t["True_class"] == n).astype(int).to_numpy(), t[n].to_numpy())  # noqa: F821
                          for n in names if 0 < (t["True_class"] == n).sum() < len(t)]))


def val_cutoff(d):
    """combo_findings.py's validation cut-off: the P(dementia) cut-off with the best balanced accuracy on the validation
    people (ties: nearest 0.5), then used on the test people."""
    def load(f):
        t = pd.read_csv(os.path.join(d, f))
        return (t["True_class"] == "Dementia").astype(int).to_numpy(), t["Dementia"].to_numpy()
    yv, pv = load("val_predictions.csv")
    yt, pt = load("test_predictions.csv")
    s = np.unique(pv)
    cuts = np.concatenate([[0.0], (s[:-1] + s[1:]) / 2, [1.0]])
    vb = np.array([np.mean([((pv[yv == c] >= k).astype(int) == c).mean() for c in (0, 1)]) for k in cuts])
    best = cuts[vb == vb.max()]
    cut = best[np.argmin(np.abs(best - 0.5))]
    return float(np.mean([((pt[yt == c] >= cut).astype(int) == c).mean() for c in (0, 1)]))


def report():
    rows = []
    for t in TRIALS:
        r = {"Trial": t, "Seed": 42 * t}
        people = {}
        for q in QUESTIONS:
            for arm in ARMS:
                d = os.path.join(OUT, "runs", f"trial_{t}", q, arm)
                j = json.load(open(os.path.join(d, "result.json")))
                tp = pd.read_csv(os.path.join(d, "test_predictions.csv"))
                people.setdefault(q, list(tp["Person"]))
                assert list(tp["Person"]) == people[q], "arms of a trial have different test people"
                r[f"{q}_{arm}_balanced"] = j["Balanced_Accuracy"]
                if q == "Q2":
                    r[f"{q}_{arm}_AUC"] = j["AUC"]
                    r[f"{q}_{arm}_dementia_found"] = j["Recall_Dementia"]
                    r[f"{q}_{arm}_val_cutoff_balanced"] = val_cutoff(d)
                else:
                    r[f"{q}_{arm}_AUC"] = macro_auc(tp)
                r[f"{q}_{arm}_epoch"] = j["Chosen_epoch"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary_by_trial.csv"), index=False)
    lines = []
    for q in QUESTIONS:
        for score in ["balanced", "AUC"] + (["val_cutoff_balanced", "dementia_found"] if q == "Q2" else []):
            ref = df[f"{q}_2d_z99_{score}"]
            parts = [f"slice 29 {ref.mean():.3f} ± {ref.std():.3f}"]
            for arm in ARMS[1:]:
                x = df[f"{q}_{arm}_{score}"]
                parts.append(f"{arm} {x.mean():.3f} ± {x.std():.3f} (higher than slice 29 in {(x > ref + 1e-12).sum()}, "
                             f"equal {(abs(x - ref) <= 1e-12).sum()} of {len(x)})")
            lines.append(f"{q} {score}: " + "; ".join(parts))
    log("mean ± SD over trials:\n  " + "\n  ".join(lines))


def main():
    log(f"OASIS-1 all-people test: CPU {torch.get_num_threads()} threads; output {OUT}")
    for t in TRIALS:
        for q in QUESTIONS:
            for arm in ARMS:
                do(t, q, arm)
    report()
    log("Done")


if __name__ == "__main__":
    main()
