"""
NACC experiments: does the same model do better with NACC pictures than with the OASIS-1 (Kaggle) pictures?
===========================================================================================================
Uses exactly the project's model and training (code/KAGGLE/step2_train_and_test.py: ResNet-18 with ImageNet weights,
128 x 128, Adam 1e-4, batch 32, class-weighted loss, a fixed 4 epochs, no augmentation), the same 4 classes and
the same seeds (trial x 42), on the NACC slice-29-style pictures made by code/NACC/preprocess.py.
Classes from the global CDR: 0 = NonDemented, 0.5 = VeryMildDemented, 1 = MildDemented, 2 or 3 = ModerateDemented
(OASIS-1 has no CDR 3; NACC has 37 people with CDR 3).

Who is in: people whose picture exists, minus (a) people whose file name holds a different person's number,
(b) scans with a voxel side over 2.5 mm (thick-slice), (c) alignment failures (fit with the OASIS average below
--min-corr, default 0.25: the fit falls with age and CDR, so a high cut-off would remove the sickest people).

Experiments (each 7 trials, people split 80/20 within each class, like step 1; SCAN people unless noted):
  nacc200    200 NACC people with the OASIS class counts (100 / 70 / 28 / 2): same size, different data
  all        every SCAN person; also the controls age_only and meta_only and the cross tests (see below)
  near90     like 'all' but only people whose CDR visit is within 90 days of the scan (label timing)
  curve      the 'all' test people, but training on only 200 / 500 / 1000 / 2000 of the training people
  sites      whole centres held out for testing (about 20% of the people): does it work at a new centre?
  ownmask    people who have both kinds of picture, same splits: OASIS-mask pictures vs pictures cut with each
             person's own brain outline (HD-BET)
  pooled     SCAN and the older NACC MRI set together, with results split by source; also meta_only
  field      train on 3T people only; test on held-out 3T people and on all 1.5T people (older set). Run twice:
             training on all 3T people, and (field_older_*) on older-set 3T people only, the fair comparison
  tabular    FreeSurfer measures only (hippocampus, ventricles, grey matter, white-matter lesions, per head size,
             and age): what the standard brain measures achieve without the pictures
  oasis_age  the age-only control on the project's own OASIS splits (same estimator as the NACC controls)
  oasis_replicate  re-trains the project's OASIS result with this script's code: it must give about 160 of 287
  slices     the brain SLICE as the independent variable: 7 levels every 10 mm (z 59, 69, 79, 89, 99, 109, 119; z 99 =
             slice 29), SCAN people, --repeats seeds per slice; in each repeat every slice uses the SAME train / test people
             (a paired comparison). Pictures from code/NACC/make_slices.py
  oasis_slices  the same 7 levels on the 200 OASIS people, with the project's own splits (trial 1, 2, 3 ... = repeat)
Controls recorded with 'all' / 'nacc200': age_only (age and age^2), meta_only (age, sex, older-set flag and one
column per centre: what the data could predict WITHOUT the brain picture).
Cross tests recorded with 'all': each NACC model on the 200 OASIS pictures; the saved OASIS model of the same trial
on the NACC test people, as they are and mirrored left-right (does the left-right convention matter?).

Outputs:
  SAMPLE/NACC/runs/experiments/experiment_runs.csv  one row per trial: counts, accuracy, balanced accuracy, recall per class
                                         (numbers only, no NACC rows; this file can be kept in git)
  SAMPLE/NACC/runs/slices/experiments/<name>_trial_N.csv  each test person's answer (NACC data: git-ignored)
  --smoke: a fast logic test (1 trial, 1 epoch, 500 people) that writes to SAMPLE/NACC/runs/logs/smoke/* instead

USAGE (project environment):  .venv/bin/python code/NACC/experiments.py <experiments> [options]
  experiments: nacc200 all near90 curve sites ownmask pooled field tabular oasis_age oasis_replicate slices oasis_slices
  options:     --device mps|cpu   default: the Mac GPU (mps), which does NOT repeat a run exactly; cpu does (slower)
               --min-corr 0.25    quality cut-off (fit with the OASIS average); -1 keeps everyone
               --prefix name_     prefix for the result rows (e.g. confirm_, nocut_, cpu_, pilot_)
               --repeats N --repeat-from K --slices 59,69,99   slice experiments (seed = repeat x 42)
               --smoke            fast logic test
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "KAGGLE"))
from common import (CATEGORIES, DATASET_DIR, EPOCHS, FOLDER_TO_INDEX, IMAGE_SIZE, NUM_TRIALS, RANDOM_SEED_BASE,  # noqa: E402
                    SPLITS_DIR, TEST_FRACTION)
from step2_train_and_test import TRANSFORM, train  # noqa: E402

PROJECT = os.path.dirname(CODE)
NACC = os.path.join(PROJECT, "SAMPLE", "NACC")
SBM = os.path.join(NACC, "quick_access", "scan_clariti_mri", "investigator_scan_clariti_mrisbm_nacc75.csv")
PICTURES = {"oasis_mask": os.path.join(NACC, "pictures"), "own_mask": os.path.join(NACC, "pictures_own_mask")}
SLICES = (59, 69, 79, 89, 99, 109, 119)               # every 10 mm; z 99 = Kaggle slice 29
PICTURES.update({f"z{z}": os.path.join(NACC, "work", f"pictures_z{z}") for z in SLICES})
OASIS_SLICES = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "slices")
REPEATS = 1             # --repeats: seeds per slice in the slice experiments (decided by code/NACC/seed_test.py)
REPEAT_FROM = 1         # --repeat-from: first repeat number (seed = repeat x 42); a confirmation run uses new seeds
SLICE_LIST = SLICES     # --slices: which slices to run (default all 7)
OUT_DIR = os.path.join(PROJECT, "SAMPLE", "NACC", "runs", "experiments")
RUNS_CSV = os.path.join(PROJECT, "SAMPLE", "NACC", "runs", "experiments", "experiment_runs.csv")
CDR_TO_CLASS = {0.0: "NonDemented", 0.5: "VeryMildDemented", 1.0: "MildDemented", 2.0: "ModerateDemented",
                3.0: "ModerateDemented"}
OASIS_COUNTS = {"NonDemented": 100, "VeryMildDemented": 70, "MildDemented": 28, "ModerateDemented": 2}
INDEX_TO_FOLDER = {v: k for k, v in FOLDER_TO_INDEX.items()}
RESIZE = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
PREFIX = ""              # --prefix pilot_ keeps early runs apart from the final ones
TRIALS = NUM_TRIALS      # --smoke lowers these two
EPOCHS_USED = EPOCHS


# ----------------------------------------------------------------------------------------------- people
def demographics(man):
    """Sex (NACCSEX 2 = female) at the clinic visit used for each label; read once and cached."""
    cache = os.path.join(NACC, "work", "uds_demographics.csv")
    if not os.path.exists(cache):
        u = pd.read_csv(os.path.join(NACC, "quick_access", "investigator_nacc75.csv"), low_memory=False,
                        usecols=["NACCID", "VISITDATE", "NACCSEX"])
        u = u[u["NACCID"].isin(set(man["NACCID"]))].drop_duplicates(["NACCID", "VISITDATE"])
        u.to_csv(cache, index=False)
    dem = pd.read_csv(cache)
    dem["VISITDATE"] = pd.to_datetime(dem["VISITDATE"], errors="coerce")
    return dem


def people(min_corr, subset=None):
    """NACC people with a picture, their class, data source (SCAN = the 2020+ SCAN project, all 3T; older = the older
    NACC MRI set, 2005-2021), field strength (tesla) and sex, after the quality rules in the docstring."""
    man = pd.read_csv(os.path.join(NACC, "scan_t1", "manifest.csv"), dtype={"LONIIMAGET1": str})
    man["SOURCE"], man["FIELD_T"] = "SCAN", 3.0
    older_path = os.path.join(NACC, "older_t1", "manifest.csv")
    # The workbooks use the SCAN set.
    if os.path.exists(older_path):
        older = pd.read_csv(older_path)
        older["SOURCE"] = "older"
        older["FIELD_T"] = older["MRIFIELD"].map({1: 1.5, 2: 3.0})
        man = pd.concat([man, older[[c for c in older.columns if c in man.columns or c in ("MRIFIELD",)]]],
                        ignore_index=True)
    man["VISITDATE"] = pd.to_datetime(man["VISITDATE"], errors="coerce")
    man = man.merge(demographics(man), on=["NACCID", "VISITDATE"], how="left")
    reg = pd.read_csv(os.path.join(NACC, "work", "register_log.csv"))
    if "error" in reg.columns:
        reg = reg[reg["error"].isna()]
    reg = reg.drop_duplicates("NACCID", keep="last")
    d = man.merge(reg, on="NACCID")
    d = d[[os.path.exists(os.path.join(PICTURES["oasis_mask"], p + ".png")) for p in d["NACCID"]]]
    n_pic = len(d)
    emb = d["FILE"].astype(str).str.extract(r"(NACC\d{6})")[0]             # (a) a person's number inside the file name
    d = d[~(emb.notna() & (emb != d["NACCID"]))]
    n_a = n_pic - len(d)
    conv = pd.read_csv(os.path.join(NACC, "work", "convert_log.csv")).drop_duplicates("NACCID", keep="last")
    side = conv["voxel_mm"].astype(str).str.split("x", expand=True).apply(pd.to_numeric, errors="coerce").max(axis=1)
    thick = set(conv.loc[side > 2.5, "NACCID"])                              # (b) thick-slice scans
    n_before = len(d)
    d = d[~d["NACCID"].isin(thick)]
    n_b = n_before - len(d)
    n_before = len(d)
    d = d[d["corr_with_oasis_mean"] >= min_corr].copy()                      # (c) alignment failures
    d["Category"] = d["CDRGLOB"].map(CDR_TO_CLASS)
    assert d["Category"].notna().all() and d["NACCSEX"].notna().mean() > 0.999, "labels or sex missing"
    print(f"{n_pic} people with a picture; removed: wrong file-name person {n_a}, thick slices {n_b}, fit < {min_corr} "
          f"{n_before - len(d)}; kept {len(d)}; by source {d['SOURCE'].value_counts().to_dict()}")
    d = d.sort_values("NACCID").reset_index(drop=True)
    if subset:
        d = subsample(d, subset, 0).sort_values("NACCID").reset_index(drop=True)
    return d


def split(d, seed):
    """Step 1's rule: within each class, a random 20% of the people (at least 1) are test people."""
    rng = np.random.RandomState(seed)
    test = set()
    for c in CATEGORIES:
        ids = sorted(d.loc[d["Category"] == c, "NACCID"])
        n = max(1, int(round(TEST_FRACTION * len(ids)))) if ids else 0
        test |= {ids[i] for i in rng.permutation(len(ids))[:n]}
    return d[~d["NACCID"].isin(test)], d[d["NACCID"].isin(test)]


def subsample(d, n, seed):
    """n people keeping the class shares of d (at least 1 per class present)."""
    rng = np.random.RandomState(seed)
    parts = []
    for c, g in d.groupby("Category"):
        k = min(len(g), max(1, int(round(n * len(g) / len(d)))))
        parts.append(g.iloc[rng.permutation(len(g))[:k]])
    return pd.concat(parts)


def load(rows, kind="oasis_mask"):
    imgs = [RESIZE(Image.open(os.path.join(PICTURES[kind], p + ".png")).convert("RGB")) for p in rows["NACCID"]]
    return imgs, [FOLDER_TO_INDEX[c] for c in rows["Category"]]


def predict(model, images, device):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(images), 128):
            x = torch.stack([TRANSFORM(i) for i in images[s:s + 128]]).to(device)
            out.append(torch.softmax(model(x), 1).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- scoring
def scores(true, prob):
    true = np.asarray(true)
    pred = prob.argmax(1)
    row = {"n_test": len(true), "accuracy": (pred == true).mean()}
    rec = {}
    for c in CATEGORIES:
        k = FOLDER_TO_INDEX[c]
        if (true == k).any():
            rec[c] = (pred[true == k] == k).mean()
        row[f"recall_{c}"] = rec.get(c, np.nan)
        row[f"n_test_{c}"] = int((true == k).sum())
    row["balanced_accuracy"] = np.mean(list(rec.values()))
    nd = FOLDER_TO_INDEX["NonDemented"]
    row["two_class_accuracy"] = ((pred == nd) == (true == nd)).mean()   # CDR 0 vs CDR 0.5 or more
    row["always_nondemented"] = (true == nd).mean()
    return row


def record(exp, trial, train_rows, test_rows, prob, extra=None):
    exp = PREFIX + exp
    true = np.array([FOLDER_TO_INDEX[c] for c in test_rows["Category"]])
    row = {"experiment": exp, "trial": trial, "seed": trial * RANDOM_SEED_BASE, "n_train": len(train_rows),
           **scores(true, prob), **(extra or {})}
    if "SOURCE" in test_rows and test_rows["SOURCE"].nunique() > 1:           # results split by data source
        for s, idx in test_rows.reset_index(drop=True).groupby("SOURCE").indices.items():
            sc = scores(true[idx], prob[idx])
            row.update({f"accuracy_{s}": sc["accuracy"], f"balanced_accuracy_{s}": sc["balanced_accuracy"],
                        f"n_test_{s}": len(idx)})
    os.makedirs(OUT_DIR, exist_ok=True)
    keep = [c for c in ("NACCID", "Category", "CDRGLOB", "NACCADC", "NACCAGE", "DAYS_APART", "SOURCE", "FIELD_T")
            if c in test_rows]
    out = test_rows[keep].copy() if "NACCID" in test_rows else test_rows.copy()
    out["Predicted"] = [INDEX_TO_FOLDER[i] for i in prob.argmax(1)]
    for c in CATEGORIES:
        out[f"P_{c}"] = prob[:, FOLDER_TO_INDEX[c]].round(4)
    out.to_csv(os.path.join(OUT_DIR, f"{exp}_trial_{trial}.csv"), index=False)
    os.makedirs(os.path.dirname(RUNS_CSV), exist_ok=True)
    runs = pd.read_csv(RUNS_CSV) if os.path.exists(RUNS_CSV) else pd.DataFrame()
    if len(runs):
        runs = runs[~((runs["experiment"] == exp) & (runs["trial"] == trial))]
    pd.concat([runs, pd.DataFrame([row])]).sort_values(["experiment", "trial"]).to_csv(RUNS_CSV, index=False)
    print(f"  {exp} trial {trial}: train {len(train_rows)}, test {row['n_test']}, accuracy {row['accuracy']:.3f}, "
          f"balanced {row['balanced_accuracy']:.3f} (always NonDemented {row['always_nondemented']:.3f})", flush=True)


# ----------------------------------------------------------------------------------------------- controls
def fit_predict_lr(x_tr, y_tr, x_te, seed, l2=1e-3):
    """Multinomial logistic regression with the same inverse-frequency class weights as the picture model."""
    torch.manual_seed(seed)
    x, y = torch.tensor(np.asarray(x_tr), dtype=torch.float32), torch.tensor(np.asarray(y_tr))
    counts = np.bincount(np.asarray(y_tr), minlength=4)
    w = torch.tensor(len(y_tr) / (4 * np.maximum(counts, 1)), dtype=torch.float32)
    lin = nn.Linear(x.shape[1], 4)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=300, line_search_fn="strong_wolfe")
    ce = nn.CrossEntropyLoss(weight=w)

    def closure():
        opt.zero_grad()
        loss = ce(lin(x), y) + l2 * (lin.weight ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return torch.softmax(lin(torch.tensor(np.asarray(x_te), dtype=torch.float32)), 1).numpy()


def design(tr, te, kind, age_col="NACCAGE"):
    """'age': age and age^2.  'meta': also sex, older-set flag and one column per centre seen in training."""
    mu, sd = tr[age_col].mean(), tr[age_col].std() + 1e-6
    sites = sorted(tr["NACCADC"].unique()) if kind == "meta" else []

    def f(d):
        z = (d[age_col].values - mu) / sd
        cols = [z, z ** 2]
        if kind == "meta":
            cols += [(d["NACCSEX"].values == 2).astype(float), (d["SOURCE"].values == "older").astype(float)]
            cols += [(d["NACCADC"].values == s).astype(float) for s in sites]
        return np.c_[tuple(cols)]
    return f(tr), f(te)


def controls(prefix, tr, te, trial, seed, kinds=("age", "meta")):
    y = [FOLDER_TO_INDEX[c] for c in tr["Category"]]
    for kind in kinds:
        x_tr, x_te = design(tr, te, kind)
        record(f"{prefix}_{kind}_only", trial, tr, te, fit_predict_lr(x_tr, y, x_te, seed))


def oasis_age_only():
    """The age-only control on the project's own 7 OASIS splits (SAMPLE/KAGGLE/splits), same estimator as the NACC ones."""
    ages = pd.read_csv(os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "kaggle_to_oasis1_mapping.csv"))[
        ["Category", "Person", "Age"]]
    for trial in range(1, TRIALS + 1):
        s = pd.read_csv(os.path.join(SPLITS_DIR, f"trial_{trial}_split.csv")).merge(ages, on=["Category", "Person"])
        assert len(s) == 200, len(s)
        tr, te = s[s["Split"] == "train"], s[s["Split"] == "test"]
        x_tr, x_te = design(tr, te, "age", age_col="Age")
        record("oasis_age_only", trial, tr, te[["Category", "Person", "Age"]],
               fit_predict_lr(x_tr, [FOLDER_TO_INDEX[c] for c in tr["Category"]], x_te, trial * RANDOM_SEED_BASE))


def tabular_baseline(d):
    """FreeSurfer measures only (each per head size) plus age, on the SCAN people that have them."""
    cols = ["CEREBRUMTCV", "GM", "WMH", "HIPPOCAMPUS", "LEFTLATERALVENTRICLE", "RIGHTLATERALVENTRICLE"]
    sbm = pd.read_csv(SBM, usecols=["LONIIMAGET1"] + cols, dtype={"LONIIMAGET1": str}).drop_duplicates("LONIIMAGET1")
    for c in cols:
        sbm[c] = pd.to_numeric(sbm[c], errors="coerce")
        sbm.loc[sbm[c] <= 0, c] = np.nan
    f = d[d["SOURCE"] == "SCAN"].merge(sbm, on="LONIIMAGET1", how="inner")
    f["hippo"], f["vent"] = f["HIPPOCAMPUS"] / f["CEREBRUMTCV"], (f["LEFTLATERALVENTRICLE"] + f["RIGHTLATERALVENTRICLE"]) / f["CEREBRUMTCV"]
    f["gm"], f["wmh"] = f["GM"] / f["CEREBRUMTCV"], f["WMH"] / f["CEREBRUMTCV"]
    feats = ["NACCAGE", "hippo", "vent", "gm", "wmh"]
    f = f.dropna(subset=feats)
    print(f"tabular: {len(f)} SCAN people with FreeSurfer measures")
    for trial in range(1, TRIALS + 1):
        seed = trial * RANDOM_SEED_BASE
        tr, te = split(f, seed)
        mu, sd = tr[feats].mean(), tr[feats].std() + 1e-9
        x_tr, x_te = ((tr[feats] - mu) / sd).values, ((te[feats] - mu) / sd).values
        record("tabular_freesurfer", trial, tr, te, fit_predict_lr(x_tr, [FOLDER_TO_INDEX[c] for c in tr["Category"]], x_te, seed))


# ----------------------------------------------------------------------------------------------- OASIS side
def oasis_pictures():
    """The 200 OASIS-1 (Kaggle) slice-29 pictures with their class."""
    rows = pd.read_csv(os.path.join(SPLITS_DIR, "trial_1_split.csv"))[["Category", "Person", "File"]].reset_index(drop=True)
    assert len(rows) == 200
    imgs = [RESIZE(Image.open(os.path.join(DATASET_DIR, r.Category, r.File)).convert("RGB")) for r in rows.itertuples()]
    return rows, imgs


def oasis_model(trial, device):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 4)
    ck = torch.load(os.path.join(PROJECT, "checkpoints", "KAGGLE", "4_stages_slice29", f"trial_{trial}_model.pth"), map_location="cpu",
                    weights_only=False)   # the project's own saved models (they also store the trial number and accuracy)
    m.load_state_dict(ck["model_state_dict"])
    return m.to(device)


def oasis_replicate(device):
    """Re-train the project's OASIS result (its own 7 splits) with this script's train/predict/score code."""
    for trial in range(1, TRIALS + 1):
        seed = trial * RANDOM_SEED_BASE
        s = pd.read_csv(os.path.join(SPLITS_DIR, f"trial_{trial}_split.csv"))
        tr, te = s[s["Split"] == "train"], s[s["Split"] == "test"]

        def imgs(rows):
            return ([RESIZE(Image.open(os.path.join(DATASET_DIR, r.Category, r.File)).convert("RGB")) for r in rows.itertuples()],
                    [FOLDER_TO_INDEX[c] for c in rows["Category"]])
        model = train(*imgs(tr), EPOCHS_USED, seed, device)
        record("oasis_replicate", trial, tr, te[["Category", "Person", "File"]], predict(model, imgs(te)[0], device))


# ----------------------------------------------------------------------------------------------- slice experiments
def slices_experiment(d_all, device):
    """Slice as the independent variable (SCAN people). Repeat r uses seed r x 42 for BOTH the split and the training, and
    the same split for all 7 slices, so slices are compared on the same people."""
    t0 = time.time()
    d = d_all[d_all["SOURCE"] == "SCAN"]
    d = d[[all(os.path.exists(os.path.join(PICTURES[f"z{z}"], p + ".png")) for z in SLICES) for p in d["NACCID"]]]
    print(f"slices: {len(d)} people with all 7 slices, classes {d['Category'].value_counts().to_dict()}, {REPEATS} repeat(s)",
          flush=True)
    for r in range(REPEAT_FROM, REPEAT_FROM + REPEATS):
        seed = r * RANDOM_SEED_BASE
        tr, te = split(d, seed)
        for z in SLICE_LIST:
            model = train(*load(tr, f"z{z}"), EPOCHS_USED, seed, device)
            record(f"slice_z{z}", r, tr, te, predict(model, load(te, f"z{z}")[0], device), {"slice_z": z})
    print(f"slices: {(time.time() - t0) / 60:.1f} min", flush=True)


def oasis_slices_experiment(device):
    """The same 7 levels on the 200 OASIS people; repeat r = the project's trial r split (seed r x 42)."""
    t0 = time.time()
    for r in range(1, REPEATS + 1):
        seed = r * RANDOM_SEED_BASE
        s = pd.read_csv(os.path.join(SPLITS_DIR, f"trial_{r}_split.csv"))
        tr, te = s[s["Split"] == "train"], s[s["Split"] == "test"]
        for z in SLICES:
            def imgs(rows):
                return ([RESIZE(Image.open(os.path.join(OASIS_SLICES, f"z{z}", x.Category, f"{x.Person}.png")).convert("RGB"))
                         for x in rows.itertuples()], [FOLDER_TO_INDEX[c] for c in rows["Category"]])
            model = train(*imgs(tr), EPOCHS_USED, seed, device)
            record(f"oasis_slice_z{z}", r, tr, te[["Category", "Person", "File"]], predict(model, imgs(te)[0], device),
                   {"slice_z": z})
    print(f"oasis_slices: {(time.time() - t0) / 60:.1f} min", flush=True)


# ----------------------------------------------------------------------------------------------- the experiments
def run(exp, d_all, device):
    t0 = time.time()
    d = d_all if exp in ("pooled", "field") else d_all[d_all["SOURCE"] == "SCAN"]
    if exp == "near90":
        d = d[d["DAYS_APART"] <= 90]
    if exp == "ownmask":   # same people, both kinds of picture: a paired comparison
        d = d[[os.path.exists(os.path.join(PICTURES["own_mask"], p + ".png")) for p in d["NACCID"]]]
    print(f"{exp}: {len(d)} people, classes {d['Category'].value_counts().to_dict()}", flush=True)
    if exp == "all":
        orows, oimgs = oasis_pictures()
    for trial in range(1, TRIALS + 1):
        seed = trial * RANDOM_SEED_BASE
        if exp == "nacc200":
            pick = pd.concat([d[d["Category"] == c].sample(n=min(n, int((d["Category"] == c).sum())), random_state=seed)
                              for c, n in OASIS_COUNTS.items()])
            tr, te = split(pick, seed)
        elif exp == "sites":
            rng = np.random.RandomState(seed)
            sizes = d["NACCADC"].value_counts()
            test_sites, n = [], 0
            for s in sizes.index[rng.permutation(len(sizes))]:
                if n >= 0.2 * len(d):
                    break
                test_sites.append(s)
                n += sizes[s]
            te, tr = d[d["NACCADC"].isin(test_sites)], d[~d["NACCADC"].isin(test_sites)]
        elif exp == "field":
            # train on 3T people only; test on held-out 3T people AND on every 1.5T person (all of them are in the older
            # set). Two versions: training on all 3T people (3T is 95% SCAN and 1.5T is 100% older set, so this mixes
            # field strength with data source) and training on older-set 3T people only (the fair comparison).
            for tag, dd in (("", d), ("older_", d[d["SOURCE"] == "older"])):
                tr, te3 = split(dd[dd["FIELD_T"] == 3.0], seed)
                te15 = dd[dd["FIELD_T"] == 1.5]
                if len(tr) == 0 or len(te3) == 0:
                    continue
                model = train(*load(tr), EPOCHS_USED, seed, device)
                record(f"field_{tag}train3T_test3T", trial, tr, te3, predict(model, load(te3)[0], device))
                if len(te15):
                    record(f"field_{tag}train3T_test1.5T", trial, tr, te15, predict(model, load(te15)[0], device))
                else:
                    print("  no 1.5T people with a picture yet: skipped", flush=True)
            continue
        else:
            tr, te = split(d, seed)
        if len(te) == 0 or len(tr) == 0:
            print(f"  trial {trial}: empty train or test group, skipped", flush=True)
            continue
        if exp == "ownmask":
            for kind, name in (("oasis_mask", "ownmask_pair_oasis_mask"), ("own_mask", "ownmask_pair_own_mask")):
                model = train(*load(tr, kind), EPOCHS_USED, seed, device)
                record(name, trial, tr, te, predict(model, load(te, kind)[0], device))
            continue
        if exp == "curve":
            for n in (200, 500, 1000, 2000):
                if n < len(tr):
                    sub = subsample(tr, n, seed)
                    model = train(*load(sub), EPOCHS_USED, seed, device)
                    record(f"curve_{n}", trial, sub, te, predict(model, load(te)[0], device))
            continue
        if exp in ("nacc200", "all"):
            controls(exp, tr, te, trial, seed)
        elif exp == "pooled":
            controls(exp, tr, te, trial, seed, kinds=("meta",))
        model = train(*load(tr), EPOCHS_USED, seed, device)
        record(exp, trial, tr, te, predict(model, load(te)[0], device),
               {"test_sites": len(set(te["NACCADC"]))} if exp == "sites" else None)
        if exp == "all":
            # the same NACC model on the 200 OASIS pictures, and the saved OASIS model of this trial on these NACC
            # test people (both directions of "does it carry over to the other data set?"), and the OASIS model on
            # the NACC pictures mirrored left-right (if the left-right convention mattered, it would do worse)
            record("cross_nacc_model_on_oasis", trial, tr, orows, predict(model, oimgs, device))
            om = oasis_model(trial, device)
            timgs = load(te)[0]
            blank = pd.DataFrame(index=range(159))
            record("cross_oasis_model_on_nacc", trial, blank, te, predict(om, timgs, device))
            record("cross_oasis_model_on_nacc_mirrored", trial, blank, te, predict(om, [ImageOps.mirror(i) for i in timgs], device))
    print(f"{exp}: {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+", choices=["nacc200", "all", "near90", "curve", "sites", "ownmask", "pooled",
                                                       "field", "tabular", "oasis_age", "oasis_replicate", "slices",
                                                       "oasis_slices"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--min-corr", type=float, default=0.25)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--repeats", type=int, default=1, help="seeds per slice in the slice experiments")
    ap.add_argument("--repeat-from", type=int, default=1, help="first repeat (seed = repeat x 42)")
    ap.add_argument("--slices", default="", help="comma-separated slice levels, e.g. 59,69,99 (default: all 7)")
    ap.add_argument("--smoke", action="store_true", help="fast logic test: 1 trial, 1 epoch, 500 people, separate output")
    a = ap.parse_args()
    PREFIX = a.prefix
    REPEATS = a.repeats
    REPEAT_FROM = a.repeat_from
    SLICE_LIST = tuple(int(x) for x in a.slices.split(",")) if a.slices else SLICES
    subset = None
    if a.smoke:
        TRIALS, EPOCHS_USED, subset = 1, 1, 500
        OUT_DIR = os.path.join(PROJECT, "SAMPLE", "NACC", "runs", "logs", "smoke", "experiments")
        RUNS_CSV = os.path.join(PROJECT, "SAMPLE", "NACC", "runs", "logs", "smoke", "runs.csv")
    need_people = any(e not in ("oasis_age", "oasis_replicate", "oasis_slices") for e in a.experiments)
    data = people(a.min_corr, subset) if need_people else None
    if data is not None:
        print("people per class:", data["Category"].value_counts().to_dict(), "| device", a.device)
    for e in a.experiments:
        if e == "oasis_age":
            oasis_age_only()
        elif e == "oasis_replicate":
            oasis_replicate(torch.device(a.device))
        elif e == "tabular":
            tabular_baseline(data)
        elif e == "slices":
            slices_experiment(data, torch.device(a.device))
        elif e == "oasis_slices":
            oasis_slices_experiment(torch.device(a.device))
        else:
            run(e, data, torch.device(a.device))
