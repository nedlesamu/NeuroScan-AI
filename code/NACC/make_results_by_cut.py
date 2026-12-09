"""
NeuroScan results with the NACC data, where the 7 trials differ by CUT (brain level) instead of by seed
=======================================================================================================
Everything else is the project's own pipeline, called unchanged:
  code/KAGGLE/common.py               classes, the trial-CSV format (teacher's P Value columns, TP/FP/FN/TN, statistics)
  code/KAGGLE/step2_train_and_test.py train(): ResNet-18 with ImageNet weights, 128 x 128, Adam 1e-4, batch 32,
                               class-weighted loss, a fixed 4 epochs, no augmentation; on the CPU, like the project
  code/KAGGLE/step3_report.py         summary, recall and confusion graphs, the workbook (same tabs and layout)
The only two changes:
  1. the dataset: the NACC SCAN people (one T1 scan each, CDR from a visit within a year, the quality rules of
     code/NACC/experiments.py) instead of the 200 Kaggle (OASIS-1) people. CDR 0 / 0.5 / 1 / 2-3 are the 4 stages.
  2. the trials: trial 1-7 = cut z 59, 69, 79, 89, 99, 109, 119 (every 10 mm; z 99 = the project's slice 29)
     instead of seeds 42-294. The seed is 42 (the project's trial-1 seed) in every trial, so all 7 trials have the
     SAME training and test people and the same training randomness: only the cut changes.
The texts that name the data or the trial variable (dataset graph, accuracy graph, Summary "Cut" column, the two
picture figures) say so; the people are named by their NACCID.

Output: SAMPLE/NACC/by_cut/ (the same kinds of files as the project's results: splits, trials, summary, graphs, workbook; NACC data,
        git-ignored, do not share: it lists people)
USAGE (project environment):
    .venv/bin/python code/NACC/make_results_by_cut.py              # all 7 trials, then the report
    .venv/bin/python code/NACC/make_results_by_cut.py --report-only
    .venv/bin/python code/NACC/make_results_by_cut.py --smoke      # logic test: 300 people, 1 epoch, other folder
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CODE, "KAGGLE"))
sys.path.insert(0, os.path.join(CODE, "NACC"))
import common  # noqa: E402
import nacc_paths as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--report-only", action="store_true")
ap.add_argument("--trial", type=int, default=None)
ap.add_argument("--smoke", action="store_true")
ARGS = ap.parse_args()

NACC = os.path.join(common.PROJECT_DIR, "SAMPLE", "NACC")
OUT = os.path.join(P.SMOKE, "results_by_cut") if ARGS.smoke else P.RESULTS_BY_CUT
CUTS = (59, 69, 79, 89, 99, 109, 119)
SEED = 42
PICS = os.path.join(OUT, "dataset", "pictures") if ARGS.smoke else P.PICTURES_BY_STAGE          # copies: <PICS>/z59/<Category>/<NACCID>.png from SAMPLE/NACC/work/pictures_z59/

# Point the project's code at the new folder BEFORE importing step 2 and step 3 (they copy these names on import)
common.RESULTS_DIR = OUT
common.DATA_DIR = os.path.join(OUT, "dataset")
common.SPLITS_DIR = os.path.join(OUT, "splits")
common.TRIALS_DIR = os.path.join(OUT, "trials")
common.GRAPHS_DIR = os.path.join(OUT, "graphs")
common.CHECKPOINTS_DIR = (os.path.join(OUT, "checkpoints") if ARGS.smoke
                          else os.path.join(common.PROJECT_DIR, "checkpoints", "NACC", "slices_4_stages_Nov18_fixed_4_epochs"))
common.DATASET_DIR = os.path.join(PICS, "z99")
common.SLICE_USED = "one per trial"
if ARGS.smoke:
    common.EPOCHS = 1
import step2_train_and_test as step2  # noqa: E402
import step3_report as step3  # noqa: E402

from common import (CATEGORIES, EPOCHS, FOLDER_TO_INDEX, IMAGE_SIZE, NUM_TRIALS, ROLE_TEST, ROLE_TRAIN,  # noqa: E402
                    make_row, read_trial_csv, trial_summary, write_trial_csv)
assert NUM_TRIALS == len(CUTS)
CDR_TO_CLASS = {0.0: "NonDemented", 0.5: "VeryMildDemented", 1.0: "MildDemented", 2.0: "ModerateDemented",
                3.0: "ModerateDemented"}


# ------------------------------------------------------------------------------------------- step 1: the dataset
def build_dataset():
    import experiments as E
    d = E.people(0.25)
    d = d[d["SOURCE"] == "SCAN"]
    d = d[[all(os.path.exists(os.path.join(NACC, "work", f"pictures_z{z}", p + ".png")) for z in CUTS) for p in d["NACCID"]]]
    if ARGS.smoke:
        d = E.subsample(d, 300, 0)
    d = d.assign(Category=d["CDRGLOB"].map(CDR_TO_CLASS)).sort_values("NACCID").reset_index(drop=True)
    for z in CUTS:                                        # the project's folder layout: one folder per category
        for c in CATEGORIES:
            os.makedirs(os.path.join(PICS, f"z{z}", c), exist_ok=True)
        for r in d.itertuples():
            link = os.path.join(PICS, f"z{z}", r.Category, r.NACCID + ".png")
            if not os.path.lexists(link):
                shutil.copy2(os.path.join(NACC, "work", f"pictures_z{z}", r.NACCID + ".png"), link)
    os.makedirs(common.DATA_DIR, exist_ok=True)
    rows = []
    for c in CATEGORIES:
        n = int((d["Category"] == c).sum())
        t = max(1, int(round(common.TEST_FRACTION * n)))
        rows.append({"Category": c, "People": n, "Images (one per cut)": n * len(CUTS),
                     "Images used per trial (one cut, one per person)": n, "Training people per trial": n - t,
                     "Test people per trial": t})
    ds = pd.DataFrame(rows)
    ds = pd.concat([ds, pd.DataFrame([{"Category": "Total", **ds.drop(columns="Category").sum().to_dict()}])],
                   ignore_index=True)
    ds.to_csv(os.path.join(common.DATA_DIR, "dataset_summary.csv"), index=False)
    pd.DataFrame([{"Category": r.Category, "Person": r.NACCID, "CDR": r.CDRGLOB, "Cut (z)": z,
                   "File": f"z{z}/{r.Category}/{r.NACCID}.png"} for z in CUTS for r in d.itertuples()]).to_csv(
        os.path.join(common.DATA_DIR, "all_pictures.csv"), index=False)
    print(ds.to_string(index=False))

    # step 1's split rule, ONE split (seed 42) used by all 7 trials: the people of each category split 80/20
    os.makedirs(common.SPLITS_DIR, exist_ok=True)
    used = d[["Category", "NACCID"]].rename(columns={"NACCID": "Person"}).assign(File=lambda x: x["Person"] + ".png")
    rng = np.random.RandomState(SEED)
    class_num = {c: i + 1 for i, c in enumerate(CATEGORIES)}
    parts = []
    for c in CATEGORIES:
        people = used[used["Category"] == c].sort_values("Person").reset_index(drop=True)
        test = set(rng.permutation(len(people))[:max(1, int(round(common.TEST_FRACTION * len(people))))])
        parts.append(people.assign(Split=["test" if i in test else "train" for i in range(len(people))]))
    split = pd.concat(parts)
    split["order"] = split["Split"].map({"train": 0, "test": 10}) + split["Category"].map(class_num)
    split = split.sort_values(["order", "Person"])[["Split", "Category", "Person", "File"]]
    split["Role"] = np.where(split["Split"] == "train", ROLE_TRAIN, ROLE_TEST)
    for t in range(1, NUM_TRIALS + 1):
        split.to_csv(os.path.join(common.SPLITS_DIR, f"trial_{t}_split.csv"), index=False)
    print(f"Split (seed {SEED}, the same in all 7 trials): {(split['Split'] == 'train').sum()} training / "
          f"{(split['Split'] == 'test').sum()} test people")


# ------------------------------------------------------------------------------------------- step 2: the 7 trials
def run_trial(trial, device):
    """step 2's run_trial, with the cut of this trial as the picture folder and the fixed seed."""
    import torch
    from PIL import Image
    from torchvision import transforms
    z = CUTS[trial - 1]
    folder = os.path.join(PICS, f"z{z}")
    split = pd.read_csv(os.path.join(common.SPLITS_DIR, f"trial_{trial}_split.csv"))
    train_rows, test_rows = split[split["Split"] == "train"], split[split["Split"] == "test"]
    print(f"\n========== TRIAL {trial}/{NUM_TRIALS} (cut z {z}, seed {SEED}): {len(train_rows)} training people, "
          f"{len(test_rows)} test people, {EPOCHS} epochs ==========", flush=True)
    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))

    def load(rows):
        return ([resize(Image.open(os.path.join(folder, r.Category, r.File)).convert("RGB")) for r in rows.itertuples()],
                [FOLDER_TO_INDEX[c] for c in rows["Category"]])
    pictures = pd.concat([test_rows.assign(Role=ROLE_TEST), train_rows.assign(Role=ROLE_TRAIN)])
    model = step2.train(*load(train_rows), EPOCHS, SEED, device)
    model.eval()
    images, labels = load(test_rows)
    rows = []
    with torch.no_grad():
        for image, label in zip(images, labels):
            outputs = model(step2.TRANSFORM(image).unsqueeze(0).to(device)).squeeze(0).cpu()
            rows.append(make_row(len(rows), label, outputs))
    common.DATASET_DIR = folder                          # split_block counts the pictures of this trial's cut
    df = write_trial_csv(rows, os.path.join(common.TRIALS_DIR, f"trial_{trial}_mri_results.csv"), pictures)
    os.makedirs(common.CHECKPOINTS_DIR, exist_ok=True)
    torch.save({"trial": trial, "cut_z": z, "seed": SEED, "epochs": EPOCHS, "model_state_dict": model.state_dict(),
                "accuracy": df["Correct"].mean() * 100.0},
               os.path.join(common.CHECKPOINTS_DIR, f"trial_{trial}_model.pth"))


# ------------------------------------------------------------------------------------------- step 3: the report
def make_summary():
    """step 3's summary, with the trial's cut next to the (fixed) seed."""
    rows = []
    for t in range(1, NUM_TRIALS + 1):
        df = read_trial_csv(os.path.join(common.TRIALS_DIR, f"trial_{t}_mri_results.csv"))
        rows.append({"Trial": str(t), "Cut": f"z {CUTS[t - 1]}", "Seed": SEED, "Epochs": EPOCHS, **trial_summary(df)})
    per = pd.DataFrame(rows)
    cols = [c for c in per.columns if c not in ("Trial", "Cut", "Seed")]
    summary = pd.concat([per, pd.DataFrame([{"Trial": "Mean", **per[cols].mean().to_dict()},
                                            {"Trial": "SD", **per[cols].std(ddof=1).to_dict()}])], ignore_index=True)
    summary["Seed"] = summary["Seed"].astype("Int64")
    summary.to_csv(step3.SUMMARY_CSV, index=False)
    print(f"Saved: {step3.SUMMARY_CSV}")
    return summary


def graph_dataset(ds):
    """step 3's dataset graph with the counts and wording of this data set."""
    import matplotlib.pyplot as plt
    cats = ds[ds["Category"] != "Total"]
    total = int(ds["People"].iloc[-1])
    fig, ax = step3.new_figure(f"{total:,} people (NACC), one image each, split 80/20 in every category",
                               "People per category. The same people are training and test people in every trial: only "
                               "the cut (the brain\nlevel of the picture) changes from trial to trial.",
                               size=(10, 5.4), top=0.70, left=0.19, right=0.95, bottom=0.13)
    y = np.arange(len(cats))[::-1]
    train, test = cats["Training people per trial"].to_numpy(), cats["Test people per trial"].to_numpy()
    ax.barh(y, train, height=0.56, color=step3.BLUE, label="Training people (80%)", zorder=2)
    ax.barh(y, test, left=train, height=0.56, color=step3.ORANGE, label="Test people (20%)", zorder=2,
            edgecolor="white", linewidth=1.5)
    for yi, a, b in zip(y, train, test):
        ax.text(a + b + total * 0.008, yi, f"{a:,} + {b:,} = {a + b:,} people", va="center", fontsize=11, color=step3.INK)
    ax.set_yticks(y, cats["Category"], fontsize=11.5)
    ax.set_xlim(0, (train + test).max() * 1.45)
    ax.xaxis.grid(True, color=step3.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelcolor=step3.INK)
    ax.set_xlabel("People (one image each)")
    step3.legend_above(ax, 2)
    return step3.save(fig, "1_dataset.png")


def graph_accuracy(summary, n_test, n_non):
    """step 3's accuracy graph; each bar is one trial = one cut."""
    per = summary[summary["Trial"].str.isdigit()]
    mean, sd = step3.stat(summary, "Mean", "Accuracy"), step3.stat(summary, "SD", "Accuracy")
    always_non = 100 * n_non / n_test
    fig, ax = step3.new_figure(f"Accuracy on people the model never saw: {mean:.1f}% on average",
                               f"Each bar is one trial = one cut (brain level), tested on the same {n_test:,} new people. "
                               f"Line = mean of the 7 trials (SD {sd:.1f} points).", top=0.82, left=0.08, right=0.8,
                               bottom=0.14)
    step3.percent_axis(ax, 108)
    x = np.arange(1, NUM_TRIALS + 1)
    acc = 100 * per["Accuracy"].to_numpy()
    ax.bar(x, acc, width=0.6, color=step3.BLUE, zorder=2)
    for xi, a in zip(x, acc):
        ax.text(xi, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=11, fontweight="bold",
                path_effects=step3.HALO, zorder=4)
    ax.axhline(mean, color=step3.INK, linewidth=1.4, zorder=3)
    for yv in (25, always_non):
        ax.axhline(yv, color=step3.MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    step3.right_labels(ax, [(mean, f"Mean: {mean:.1f}%"), (25, "Chance level: 25%"),
                            (always_non, f"Always answering\nNonDemented: {always_non:.0f}%")], min_gap=9)
    ax.set_xticks(x, [f"Trial {i}\ncut z {z}" for i, z in zip(x, CUTS)])
    ax.set_xlim(0.4, NUM_TRIALS + 0.6)
    ax.set_ylabel("Accuracy")
    return step3.save(fig, "2_accuracy_by_trial.png")


def _font(size, bold=False):
    from PIL import ImageFont
    for name in (("segoeuib.ttf", "Arial Bold.ttf") if bold else ("segoeui.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def one_person_figure(splits):
    """Like step 1's one_person_32_slices.png: one NonDemented person's 7 cuts, in order (the trial of each cut)."""
    from PIL import Image, ImageDraw
    person = sorted(splits.loc[splits["Category"] == "NonDemented", "Person"].unique())[0]
    W, H, PAD, TOP = 176, 208, 6, 92
    img = Image.new("RGB", (7 * (W + PAD) + PAD, TOP + H + 2 * PAD), "white")
    draw = ImageDraw.Draw(img)
    draw.text((PAD, 8), "One person's 7 cuts (one scan, NonDemented)", font=_font(26, True), fill="#0b0b0b")
    draw.text((PAD, 46), "Horizontal cuts 10 mm apart through the same brain, lowest first. Trial N uses cut N for every "
              "person; orange = z 99, the project's slice 29.", font=_font(18), fill="#52514e")
    for i, z in enumerate(CUTS):
        x, y = PAD + i * (W + PAD), TOP
        img.paste(Image.open(os.path.join(PICS, f"z{z}", "NonDemented", person + ".png")).convert("RGB"), (x, y))
        draw.text((x + 6, y + 4), f"trial {i + 1}: z {z}", font=_font(18), fill="#eb6834")
        draw.rectangle([x - 3, y - 3, x + W + 2, y + H + 2], outline="#eb6834", width=7 if z == 99 else 4)
    path = os.path.join(common.DATA_DIR, "one_person_7_cuts.png")
    img.save(path)
    print(f"Saved: {path}")
    return path


def every_cut_figure(splits):
    """In place of step 3's '5_slice29_every_person' (all 6,000 people would not fit): the 7 cuts of 5 people of
    every category, to show each cut is the same level in everyone."""
    from PIL import Image, ImageDraw
    w, h, gap, margin, head = 88, 104, 6, 30, 40
    rows = [(c, sorted(splits.loc[splits["Category"] == c, "Person"].unique())[:5]) for c in CATEGORIES]
    width = 2 * margin + 120 + 7 * (w + gap)
    height = 130 + sum(head + len(p) * (h + gap) for _, p in rows) + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), "The 7 cuts of 20 people (5 of each category)", font=_font(30, True), fill="#0b0b0b")
    draw.text((margin, 66), "Each column is one cut (one trial). All brains were aligned to the same standard brain, so a "
              "cut is the same height in everyone.", font=_font(17), fill="#52514e")
    for i, z in enumerate(CUTS):
        draw.text((margin + 120 + i * (w + gap) + 10, 100), f"z {z}", font=_font(17, True), fill="#0b0b0b")
    y = 130
    for c, people in rows:
        draw.text((margin, y + 8), c, font=_font(20, True), fill="#0b0b0b")
        y += head
        for k, p in enumerate(people):
            draw.text((margin, y + k * (h + gap) + 40), f"person {k + 1}", font=_font(14), fill="#898781")
            for i, z in enumerate(CUTS):
                pic = Image.open(os.path.join(PICS, f"z{z}", c, p + ".png")).convert("RGB").resize((w, h), Image.LANCZOS)
                canvas.paste(pic, (margin + 120 + i * (w + gap), y + k * (h + gap)))
        y += len(people) * (h + gap)
    path = os.path.join(common.GRAPHS_DIR, "5_seven_cuts_20_people.png")
    canvas.save(path)
    print(f"Saved: {path}")
    return path


def report():
    os.makedirs(common.GRAPHS_DIR, exist_ok=True)
    summary = make_summary()
    ds = pd.read_csv(os.path.join(common.DATA_DIR, "dataset_summary.csv"))
    splits = step3.load_splits()
    test_counts = ds["Test people per trial"].iloc[:4].astype(int).tolist()
    graphs = [graph_dataset(ds),
              graph_accuracy(summary, int(ds["Test people per trial"].iloc[-1]), test_counts[0]),
              step3.graph_recall(summary, test_counts),
              step3.graph_confusion(),
              one_person_figure(splits),
              every_cut_figure(splits)]
    step3.write_workbook(summary, splits, graphs)
    from openpyxl import load_workbook                    # NACC IDs are longer than the Kaggle person numbers
    wb = load_workbook(step3.WORKBOOK)
    ws = wb["Pictures (train or test)"]
    ws.column_dimensions["B"].width, ws.column_dimensions["C"].width, ws.column_dimensions["D"].width = 13, 13, 16
    wb.save(step3.WORKBOOK)
    show = ["Trial", "Cut", "Accuracy", *step3.RECALL_COLS, "Macro_F1", "Balanced_Accuracy"]
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(summary[show].to_string(index=False))


if __name__ == "__main__":
    import torch
    if not ARGS.report_only:
        build_dataset()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")       # as step 2: the CPU on this Mac
        print(f"Device: {device}")
        for t in ([ARGS.trial] if ARGS.trial else range(1, NUM_TRIALS + 1)):
            run_trial(t, device)
    report()
