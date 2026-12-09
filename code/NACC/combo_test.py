"""
Combo test on NACC: one slice against the whole brain in 3D, for 4 stages and for healthy against dementia
=========================================================================================================
(Side test; nothing in the project's own results changes. Arms that were also given age and sex, the age + sex only control
and the FreeSurfer reference were removed on 2026-11-19 at the student's request; they are described in the long logbook,
git show 42ae1dc:Logbook.md.)
People: the 6,038 SCAN people of SAMPLE/NACC/runs/slices/results_by_cut.
Questions:
  Q4  the project's 4 stages (CDR 0 / 0.5 / 1 / 2-3), all people. Guessing: 25% balanced accuracy.
  Q2  healthy (CDR 0) against dementia (CDR 1 or more); the CDR 0.5 people are left out (4,071 people). Guessing: 50%.
Arms (all arms of a run have the same training, validation and test people):
  2d_z99, 2d_z69  the project's network: ResNet-18 with ImageNet weights, one slice (z 99 = slice 29, or z 69), 128 x 128,
                  Adam 1e-4, batch 32, class-weighted loss, no augmentation
  3d              the whole brain, cropped to the OASIS brain box at 2 mm (69 x 86 x 73, code/NACC/make_volumes.py); a 3D
                  network trained from scratch (5 blocks, 16-256 filters), Adam 1e-3, batch 8, class-weighted loss
Runs:
  trial t (1-7)   seed t x 42 (the project's seeds 42-294): the people of each stage split 80/20 with the rule of step 1 and
                  of the by-cut folder (seed 42 reproduces that folder's split exactly, checked at start); trial 1 = the first run
  new centres     Q2 only: the NACC centres in 5 groups of about equal size; each group in turn is the test group, and the
                  model trains on people from the OTHER centres only, so it cannot use what it learned about a centre or scanner
Inside each run's training people, 20% of each stage are held back for validation (old validation_people(), the run's seed);
the networks train on the other 80%. After every epoch: validation loss; result = the epoch with the lowest 5-epoch-average
validation loss (old rule), up to 10 epochs (2D) or 20 (3D). Test people are scored after every epoch (curve), the result is
read at the chosen epoch only. CPU (repeatable). 95% ranges: 2,000 bootstrap resamples of the test people.
Check before the long run: trial 1 / Q2 / 2d_z99 is trained again and must give exactly the saved answers.
--phase steady (added 2026-11-19, Q2 only, trials 1-7): 3d_lr1e-4 = the 3D arm with Adam 1e-4 (the project's learning rate)
instead of 1e-3, because the 1e-3 model jumped between epochs and leaned towards "healthy"; and the two slice arms trained
again into <arm>_val folders, which must reproduce their saved test answers exactly. Every arm of this phase also saves the
validation people's answers at the chosen epoch (val_predictions.csv), so a yes/no cut-off chosen on the validation people can
be compared fairly across all three models afterwards.
Output: SAMPLE/NACC/runs/combo_test/ (git-ignored: lists people): trial_<t>/<Q>/<arm>/, new_centres/fold_<k>/Q2/<arm>/, summary_all.csv
USAGE: .venv/bin/python code/NACC/combo_test.py [--smoke] [--only <run>/<Q>/<arm> ...]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "KAGGLE"))
sys.path.insert(0, os.path.join(CODE, "NACC"))
import common  # noqa: E402
import nacc_paths as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--only", nargs="*", default=None)
ap.add_argument("--phase", default="repeats", choices=["repeats", "steady"])
ARGS = ap.parse_args()

NACC = os.path.join(common.PROJECT_DIR, "SAMPLE", "NACC")
SRC = P.RESULTS_BY_CUT
OUT = os.path.join(P.SMOKE, "combo_test") if ARGS.smoke else os.path.join(P.THREE_D_PRIVATE, "combo_test")
MAX_EPOCHS = {"2d": 5 if ARGS.smoke else 10, "3d": 5 if ARGS.smoke else 20}
ARMS = ["3d", "2d_z69", "2d_z99"]
N_FOLDS = 5

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision import models, transforms  # noqa: E402

import experiments as E  # noqa: E402
import step2_train_and_test as step2  # noqa: E402
from common import BATCH_SIZE, CATEGORIES, FOLDER_TO_INDEX, IMAGE_SIZE, LEARNING_RATE  # noqa: E402

T0 = time.time()
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(msg):
    s = f"[{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def validation_people(rows, seed):
    """Old common.py (git 15e92a2), unchanged: 20% (rounded) of each stage's training people, if it has at least 5."""
    rng = np.random.RandomState(seed)
    held = np.zeros(len(rows), dtype=bool)
    for c in CATEGORIES:
        idx = np.where(rows["Category"].to_numpy() == c)[0]
        n = int(round(0.2 * len(idx))) if len(idx) >= 5 else 0
        held[rng.permutation(idx)[:n]] = True
    return held


# ------------------------------------------------------------------ people, splits, questions
FILE_SPLIT = pd.read_csv(os.path.join(SRC, "splits", "trial_1_split.csv"))
info = E.people(0.25)[["NACCID", "NACCADC"]].rename(columns={"NACCID": "Person"})
BASE = FILE_SPLIT[["Category", "Person", "File"]].merge(info, on="Person", how="left")
assert len(BASE) == 6038 and BASE["NACCADC"].notna().all(), "people or centres missing"
CLASS_NUM = {c: i + 1 for i, c in enumerate(CATEGORIES)}


def order_rows(d):
    """The row order of the split files: training people first, then by stage, then by person."""
    o = d["Split"].map({"train": 0, "test": 10}) + d["Category"].map(CLASS_NUM)
    return d.assign(_o=o).sort_values(["_o", "Person"]).drop(columns="_o").reset_index(drop=True)


def trial_split(seed):
    """Step 1's rule (as in make_results_by_cut.py): within each stage, sorted by person, 20% (at least 1) to test."""
    rng = np.random.RandomState(seed)
    parts = []
    for c in CATEGORIES:
        people = BASE[BASE["Category"] == c].sort_values("Person").reset_index(drop=True)
        test = set(rng.permutation(len(people))[:max(1, int(round(0.2 * len(people))))])
        parts.append(people.assign(Split=["test" if i in test else "train" for i in range(len(people))]))
    return order_rows(pd.concat(parts))


chk = trial_split(42)[["Split", "Category", "Person", "File"]]
assert chk.equals(FILE_SPLIT[["Split", "Category", "Person", "File"]].reset_index(drop=True)), \
    "seed 42 does not reproduce the by-cut split"
print("check: seed 42 reproduces the by-cut folder's split exactly (6,038 rows)")


def centre_folds():
    """The centres in N_FOLDS groups of about equal size: biggest centre first, each to the group with fewest people."""
    sizes = BASE.groupby("NACCADC").size().sort_index()
    order = sorted(sizes.index, key=lambda c: (-sizes[c], c))
    fold_of, load = {}, [0] * N_FOLDS
    for c in order:
        k = int(np.argmin(load))
        fold_of[c], load[k] = k + 1, load[k] + sizes[c]
    return fold_of


FOLD_OF = centre_folds()


def run_split(run):
    if run.startswith("trial_"):
        return trial_split(42 * int(run.split("_")[1])), 42 * int(run.split("_")[1])
    k = int(run.split("_")[-1])
    d = BASE.assign(Split=np.where(BASE["NACCADC"].map(FOLD_OF) == k, "test", "train"))
    return order_rows(d), 42


Q = {"Q4": {"name": "4 stages", "label": lambda c: FOLDER_TO_INDEX[c], "K": 4,
            "classes": {v: k for k, v in FOLDER_TO_INDEX.items()}, "keep": lambda c: True},
     "Q2": {"name": "healthy vs dementia (CDR 0 vs CDR >= 1)", "K": 2,
            "label": lambda c: 0 if c == "NonDemented" else 1, "classes": {0: "Healthy", 1: "Dementia"},
            "keep": lambda c: c != "VeryMildDemented"}}


def groups(q, run):
    split, seed = run_split(run)
    d = split[split["Category"].map(Q[q]["keep"])].copy()
    d["y"] = d["Category"].map(Q[q]["label"])
    tr, te = d[d["Split"] == "train"].reset_index(drop=True), d[d["Split"] == "test"].reset_index(drop=True)
    held = validation_people(tr, seed)
    fit, val = tr[~held].reset_index(drop=True), tr[held].reset_index(drop=True)
    if run.startswith("new_centres"):
        assert not set(fit["NACCADC"]) & set(te["NACCADC"]), "a test centre is in training"
    if ARGS.smoke:
        fit, val, te = (g.groupby("Category").head(n).reset_index(drop=True) for g, n in ((fit, 60), (val, 20), (te, 40)))
    return fit, val, te, seed


# ------------------------------------------------------------------ scores
def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    npos = int((y == 1).sum())
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def bal(y, p, K):
    pred = p.argmax(1)
    return float(np.mean([(pred[y == c] == c).mean() for c in range(K) if (y == c).any()]))


def metrics(y, p, q):
    K, names = Q[q]["K"], Q[q]["classes"]
    pred = p.argmax(1)
    out = {"Test_people": len(y), "Balanced_Accuracy": bal(y, p, K), "Accuracy": float((pred == y).mean())}
    for c in range(K):
        out[f"Recall_{names[c]}"] = float((pred[y == c] == c).mean())
    rng = np.random.RandomState(0)
    bs, au = [], []
    for _ in range(2000):
        i = rng.randint(0, len(y), len(y))
        bs.append(bal(y[i], p[i], K))
        if K == 2 and 0 < y[i].sum() < len(i):
            au.append(auc(y[i], p[i, 1]))
    out["BalAcc_95_low"], out["BalAcc_95_high"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    if K == 2:
        out["AUC"] = float(auc(y, p[:, 1]))
        out["AUC_95_low"], out["AUC_95_high"] = float(np.percentile(au, 2.5)), float(np.percentile(au, 97.5))
    return out


# ------------------------------------------------------------------ networks
class Net2D(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.body = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.body.fc = nn.Linear(self.body.fc.in_features, K)

    def forward(self, x):
        return self.body(x)


class Net3D(nn.Module):
    def __init__(self, K):
        super().__init__()
        layers, c = [], 1
        for o in (16, 32, 64, 128, 256):
            layers += [nn.Conv3d(c, o, 3, padding=1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True),
                       nn.MaxPool3d(2) if o < 256 else nn.AdaptiveAvgPool3d(1)]
            c = o
        self.body = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Linear(256, K)

    def forward(self, x):
        return self.head(self.body(x))


class Items(Dataset):
    def __init__(self, xs, ys, transform):
        self.xs, self.ys, self.t = xs, ys, transform

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, i):
        return self.t(self.xs[i]), self.ys[i]


VOL = None
VPOS = {p: i for i, p in enumerate(pd.read_csv(os.path.join(NACC, "work", "vol3d", "ids.csv"))["NACCID"])}


def inputs(kind, rows):
    if kind.startswith("2d"):
        folder = os.path.join(P.PICTURES_BY_STAGE, f"z{kind.split('_z')[1]}")
        resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        return [resize(Image.open(os.path.join(folder, r.Category, r.File)).convert("RGB")) for r in rows.itertuples()], \
            step2.TRANSFORM
    global VOL
    if VOL is None:
        VOL = np.load(os.path.join(NACC, "work", "vol3d", "vol_2mm_uint8.npy"))
        log(f"  3D volumes loaded: {VOL.shape}")
    return [VOL[VPOS[p]] for p in rows["Person"]], (lambda v: torch.from_numpy(v).float().div(255).unsqueeze(0))


def outputs(model, xs, t, bs):
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(torch.stack([t(x) for x in xs[i:i + bs]])) for i in range(0, len(xs), bs)])
    model.train()
    return out


def arm_net(q, fit, val, te, kind, seed):
    K, is3d = Q[q]["K"], kind.startswith("3d")
    torch.manual_seed(seed)
    model = Net3D(K) if is3d else Net2D(K)
    data = {}
    for nm, g in (("fit", fit), ("val", val), ("test", te)):
        xs, t = inputs(kind, g)
        data[nm] = (xs, torch.tensor(g["y"].to_numpy()))
    yf = fit["y"].to_numpy()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(yf) / (K * np.maximum(np.bincount(yf, minlength=K), 1)),
                                                        dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=(1e-4 if "lr1e-4" in kind else 1e-3) if is3d else LEARNING_RATE)
    loader = DataLoader(Items(data["fit"][0], data["fit"][1], t), batch_size=8 if is3d else BATCH_SIZE, shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(seed))
    ebs = 16 if is3d else 128
    curve, test_probs, val_probs = [], [], []
    model.train()
    for epoch in range(1, MAX_EPOCHS["3d" if is3d else "2d"] + 1):
        total, n = 0.0, 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total, n = total + loss.item() * len(y), n + len(y)
        vo = outputs(model, data["val"][0], t, ebs)
        vloss = criterion(vo, data["val"][1]).item()
        vbal = bal(data["val"][1].numpy(), torch.softmax(vo, 1).numpy(), K)
        val_probs.append(torch.softmax(vo, 1).numpy())
        tp = torch.softmax(outputs(model, data["test"][0], t, ebs), 1).numpy()
        test_probs.append(tp)
        curve.append({"Epoch": epoch, "Train_Loss": total / n, "Validation_Loss": vloss, "Validation_Balanced_Accuracy": vbal,
                      "Test_Balanced_Accuracy": bal(te["y"].to_numpy(), tp, K)})
        log(f"    epoch {epoch:2d}: train loss {total / n:.3f}, validation loss {vloss:.3f}, validation balanced {vbal:.1%}")
    c = pd.DataFrame(curve)
    sm = np.full(len(c), np.nan)
    sm[2:-2] = np.convolve(c["Validation_Loss"], np.ones(5) / 5, mode="valid")
    c["Smoothed_Loss"] = sm
    chosen = int(np.nanargmin(sm)) + 1
    c["Chosen"] = np.where(c["Epoch"] == chosen, "yes", "")
    m = metrics(te["y"].to_numpy(), test_probs[chosen - 1], q)
    m["Chosen_epoch"] = chosen
    m["Chosen_at_last_possible"] = chosen == len(c) - 2
    preds = pd.DataFrame(test_probs[chosen - 1], columns=[Q[q]["classes"][k] for k in range(K)]).assign(
        Person=te["Person"].to_numpy(), True_class=[Q[q]["classes"][k] for k in te["y"]])
    vpreds = pd.DataFrame(val_probs[chosen - 1], columns=[Q[q]["classes"][k] for k in range(K)]).assign(
        Person=val["Person"].to_numpy(), True_class=[Q[q]["classes"][k] for k in val["y"]])
    return m, c, preds, vpreds


def do(run, q, arm, folder=None, label=None):
    d = folder or os.path.join(OUT, run.replace("new_centres_", "new_centres/fold_"), q, arm)
    if os.path.exists(os.path.join(d, "result.json")):
        log(f"{run} / {q} / {arm}: already done, skipped")
        return d
    fit, val, te, seed = groups(q, run)
    log(f"{run} / {q} ({Q[q]['name']}) / {arm}: seed {seed}; {len(fit):,} fit, {len(val):,} validation, {len(te):,} test people")
    t0 = time.time()
    m, c, preds, vpreds = arm_net(q, fit, val, te, arm, seed)
    os.makedirs(d, exist_ok=True)
    c.to_csv(os.path.join(d, "curve.csv"), index=False)
    preds.to_csv(os.path.join(d, "test_predictions.csv"), index=False)
    vpreds.to_csv(os.path.join(d, "val_predictions.csv"), index=False)
    json.dump({"Run": run, "Question": q, "Arm": label or arm, "Seed": seed, "Fit_people": len(fit), "Validation_people": len(val),
               "Minutes": round((time.time() - t0) / 60, 1), **m}, open(os.path.join(d, "result.json"), "w"), indent=1)
    line = f"  RESULT {run} / {q} / {arm}: balanced accuracy {m['Balanced_Accuracy']:.1%}"
    if "AUC" in m:
        line += f", AUC {m['AUC']:.3f}"
    log(line + f", epochs {m['Chosen_epoch']}, {len(te):,} test people, {(time.time() - t0) / 60:.0f} min")
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "**", "result.json"), recursive=True))
            if "check_" not in f]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary_all.csv"), index=False)
    return d


def main():
    log(f"combo test: CPU {torch.get_num_threads()} threads; output {OUT}; centre groups (people): "
        + ", ".join(str(int((BASE['NACCADC'].map(FOLD_OF) == k).sum())) for k in range(1, N_FOLDS + 1)))
    if not ARGS.smoke:
        # check: trial 1 / Q2 / 2d_z99 again, into a separate folder; must equal the saved run exactly
        ref = os.path.join(OUT, "trial_1", "Q2", "2d_z99")
        if not os.path.exists(os.path.join(ref, "test_predictions.csv")):
            log("no saved trial 1 / Q2 / 2d_z99 yet: training it first")
            do("trial_1", "Q2", "2d_z99")
        d = do("trial_1", "Q2", "2d_z99", folder=os.path.join(OUT, "check_trial_1", "Q2", "2d_z99"))
        a, b = pd.read_csv(os.path.join(d, "test_predictions.csv")), pd.read_csv(os.path.join(ref, "test_predictions.csv"))
        diff = float(np.abs(a[["Healthy", "Dementia"]].to_numpy() - b[["Healthy", "Dementia"]].to_numpy()).max())
        same = a["Person"].equals(b["Person"]) and diff == 0.0
        log(f"CHECK trial 1 / Q2 / 2d_z99 trained again: same people {a['Person'].equals(b['Person'])}, "
            f"largest difference {diff:.2e} -> {'PASS' if same else 'FAIL'}")
        assert same, "the re-run does not reproduce trial 1; stopping"
    if ARGS.phase == "steady":
        for t in (range(1, 3) if ARGS.smoke else range(1, 8)):
            run = f"trial_{t}"
            do(run, "Q2", "3d_lr1e-4")
            for arm in ("2d_z69", "2d_z99"):
                d = do(run, "Q2", arm, folder=os.path.join(OUT, run, "Q2", arm + "_val"), label=arm + " (re-run)")
                ref = os.path.join(OUT, run, "Q2", arm, "test_predictions.csv")
                if os.path.exists(ref):
                    a, b = pd.read_csv(os.path.join(d, "test_predictions.csv")), pd.read_csv(ref)
                    diff = float(np.abs(a[["Healthy", "Dementia"]].to_numpy() - b[["Healthy", "Dementia"]].to_numpy()).max())
                    log(f"CHECK {run} / Q2 / {arm} re-run against the saved run: largest difference {diff:.2e} -> "
                        f"{'PASS' if diff == 0 and a['Person'].equals(b['Person']) else 'FAIL'}")
        log("Done")
        return
    trials = range(1, 3) if ARGS.smoke else range(2, 8)
    folds = range(1, 2) if ARGS.smoke else range(1, N_FOLDS + 1)
    plan = ([(f"trial_{t}", "Q2", a) for t in trials for a in ARMS]
            + [(f"new_centres_{k}", "Q2", a) for k in folds for a in ARMS]
            + [(f"trial_{t}", "Q4", a) for t in trials for a in ARMS])
    if ARGS.only:
        plan = [p for p in plan if "/".join(p) in ARGS.only]
    for run, q, arm in plan:
        do(run, q, arm)
    log("Done")


if __name__ == "__main__":
    main()
