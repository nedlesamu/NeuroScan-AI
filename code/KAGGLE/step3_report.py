"""
Step 3 - Report: Summary Table, Graphs and One Excel Workbook
=============================================================
Reads the 7 trial CSVs (step 2) and the dataset counts (step 1) and makes:

  SAMPLE/KAGGLE/runs/summary.csv                       each trial's numbers, plus the mean and SD
  SAMPLE/KAGGLE/runs/graphs/1_dataset.png              people per category, training vs test
  SAMPLE/KAGGLE/runs/graphs/2_accuracy_by_trial.png    accuracy of each trial
  SAMPLE/KAGGLE/runs/graphs/3_recall_by_category.png   share of each category's test people answered right
  SAMPLE/KAGGLE/runs/graphs/4_where_mistakes_go.png    confusion matrix, all 7 trials pooled
  SAMPLE/KAGGLE/runs/graphs/5_slice29_every_person.png slice 29 of all 200 people (one picture each)
  results/KAGGLE/NeuroScan_results_Kaggle.xlsx          everything in one workbook

USAGE:
    python code/KAGGLE/step3_report.py
"""

import csv
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # draw straight to image files, no window
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from common import (CATEGORIES, DATA_DIR, DATASET_DIR, GRAPHS_DIR, NUM_TRIALS, RANDOM_SEED_BASE, RESULTS_DIR, ROLE_TEST,
                    SHORT_NAME, SLICE_USED, SPLITS_DIR, TRIALS_DIR, EPOCHS, read_trial_csv, trial_summary)

SUMMARY_CSV = os.path.join(os.path.dirname(TRIALS_DIR), "summary.csv")
WORKBOOK = os.path.join(RESULTS_DIR, "NeuroScan_results_Kaggle.xlsx")

BLUE, ORANGE = "#2a78d6", "#eb6834"                    # colorblind-safe pair
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
HEAT = ["#f5f9fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SHORT = ["NonDemented", "VeryMild", "Mild", "Moderate"]
RECALL_COLS = [f"Recall_{SHORT_NAME[c]}" for c in (1, 2, 3, 4)]
HALO = [patheffects.withStroke(linewidth=3, foreground="white")]      # keeps labels readable over lines
PERCENT_COLS = ["Accuracy", *RECALL_COLS, "Macro_F1", "Balanced_Accuracy",
                "Errors_Off_By_One_Level", "Errors_With_Over_90pct_Confidence"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "savefig.dpi": 200, "savefig.facecolor": "white",
})


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def make_summary():
    rows = []
    for t in range(1, NUM_TRIALS + 1):
        df = read_trial_csv(os.path.join(TRIALS_DIR, f"trial_{t}_mri_results.csv"))
        rows.append({"Trial": str(t), "Seed": t * RANDOM_SEED_BASE, "Epochs": EPOCHS, **trial_summary(df)})
    per = pd.DataFrame(rows)
    cols = [c for c in per.columns if c not in ("Trial", "Seed")]
    summary = pd.concat([per, pd.DataFrame([{"Trial": "Mean", **per[cols].mean().to_dict()},
                                            {"Trial": "SD", **per[cols].std(ddof=1).to_dict()}])],
                        ignore_index=True)
    summary["Seed"] = summary["Seed"].astype("Int64")         # 42, not 42.0 (the Mean and SD rows have no seed)
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved: {SUMMARY_CSV}")
    return summary


def stat(summary, kind, col):
    return 100 * float(summary.loc[summary["Trial"] == kind, col].iloc[0])


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def new_figure(title, subtitle, size=(10, 6.2), **margins):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(**margins)
    fig.text(0.05, 0.955, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.05, 0.895, subtitle, fontsize=10.5, color=INK_2, va="top", linespacing=1.45)
    return fig, ax


def percent_axis(ax, top_value):
    ax.set_ylim(0, top_value)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", pad=8)


def right_labels(ax, labels, min_gap):
    """Labels at the right edge for horizontal lines, nudged apart so they never overlap."""
    labels = sorted(labels)
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < min_gap:
            labels[i] = (labels[i - 1][0] + min_gap, labels[i][1])
    for y, text in labels:
        ax.text(1.01, y, text, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=9.5, color=INK_2, linespacing=1.3)


def legend_above(ax, ncol):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=ncol, frameon=False, fontsize=10.5,
              handlelength=1.0, handleheight=1.0, borderaxespad=0, columnspacing=1.6)


def save(fig, name):
    path = os.path.join(GRAPHS_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")
    return path


# ---------------------------------------------------------------------------
# The graphs
# ---------------------------------------------------------------------------
def graph_dataset(ds):
    cats = ds[ds["Category"] != "Total"]
    fig, ax = new_figure("200 people, one image each, split 80/20 in every category",
                         "People per category in every trial (which people are test people changes from trial to trial).\n"
                         "ModerateDemented has only 2 people in the whole dataset: 1 for training, 1 for testing.",
                         size=(10, 5.4), top=0.70, left=0.19, right=0.95, bottom=0.13)
    y = np.arange(len(cats))[::-1]
    train = cats["Training people per trial"].to_numpy()
    test = cats["Test people per trial"].to_numpy()
    ax.barh(y, train, height=0.56, color=BLUE, label="Training people (80%)", zorder=2)
    ax.barh(y, test, left=train, height=0.56, color=ORANGE, label="Test people (20%)", zorder=2,
            edgecolor="white", linewidth=1.5)
    for yi, a, b in zip(y, train, test):
        ax.text(a + b + 1.5, yi, f"{a} + {b} = {a + b} people", va="center", fontsize=11, color=INK)
    ax.set_yticks(y, cats["Category"], fontsize=11.5)
    ax.set_xlim(0, 128)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("People (one image each)")
    legend_above(ax, 2)
    return save(fig, "1_dataset.png")


def graph_accuracy(summary, n_test, n_non):
    per = summary[summary["Trial"].str.isdigit()]
    mean, sd = stat(summary, "Mean", "Accuracy"), stat(summary, "SD", "Accuracy")
    always_non = 100 * n_non / n_test
    fig, ax = new_figure(f"Accuracy on people the model never saw: {mean:.1f}% on average",
                         f"Each bar is one trial, tested on {n_test} new people. Line = mean of the 7 trials "
                         f"(SD {sd:.1f} points).", top=0.82, left=0.08, right=0.8, bottom=0.12)
    percent_axis(ax, 108)
    x = np.arange(1, NUM_TRIALS + 1)
    acc = 100 * per["Accuracy"].to_numpy()
    ax.bar(x, acc, width=0.6, color=BLUE, zorder=2)
    for xi, a in zip(x, acc):
        ax.text(xi, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=11, fontweight="bold",
                path_effects=HALO, zorder=4)
    ax.axhline(mean, color=INK, linewidth=1.4, zorder=3)
    for y in (25, always_non):
        ax.axhline(y, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    right_labels(ax, [(mean, f"Mean: {mean:.1f}%"), (25, "Chance level: 25%"),
                      (always_non, f"Always answering\nNonDemented: {always_non:.0f}%")], min_gap=9)
    ax.set_xticks(x, [f"Trial {i}" for i in x])
    ax.set_xlim(0.4, NUM_TRIALS + 0.6)
    ax.set_ylabel("Accuracy")
    return save(fig, "2_accuracy_by_trial.png")


def graph_recall(summary, test_counts):
    per = summary[summary["Trial"].str.isdigit()]
    fig, ax = new_figure("Recall by category",
                         "Share of each category's test people the model answered correctly. "
                         "Bar = mean of 7 trials, line = ± SD, dots = each trial.",
                         top=0.82, left=0.08, right=0.97, bottom=0.17)
    percent_axis(ax, 112)
    for i, col in enumerate(RECALL_COLS):
        mean, sd = stat(summary, "Mean", col), stat(summary, "SD", col)
        trials = 100 * per[col].to_numpy()
        ax.bar(i, mean, width=0.5, color=BLUE, zorder=2)
        ax.errorbar(i, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4, capthick=1.2, zorder=3)
        slots = np.linspace(-1, 1, len(trials) + len(trials) % 2)[:len(trials)]
        ax.scatter(i + slots * 0.2, trials, s=30, color=INK, edgecolor="white", linewidth=0.9, zorder=4)
        top = min(max(mean + sd, trials.max()) + 1.5, 103)
        ax.text(i, top, f"{mean:.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold",
                path_effects=HALO, zorder=5)
    ax.set_xticks(range(4), [f"{name}\n{n} test {'person' if n == 1 else 'people'} per trial"
                             for name, n in zip(SHORT, test_counts)], fontsize=11)
    ax.set_ylabel("Recall")
    return save(fig, "3_recall_by_category.png")


def graph_confusion():
    counts = np.zeros((4, 4))
    for t in range(1, NUM_TRIALS + 1):
        df = read_trial_csv(os.path.join(TRIALS_DIR, f"trial_{t}_mri_results.csv"))
        np.add.at(counts, (df["Actual #"].to_numpy() - 1, df["Predicted #"].to_numpy() - 1), 1)
    share = 100 * counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.subplots_adjust(top=0.8, left=0.2, right=0.95, bottom=0.12)
    fig.text(0.05, 0.955, "Where the mistakes go", fontsize=15, fontweight="bold", va="top")
    fig.text(0.05, 0.9, "Each row is a true category and shows how its test people were answered, "
             "all 7 trials pooled.\nCell = share of the row (number of test images). "
             "The diagonal is the share answered correctly.", fontsize=10.5, color=INK_2, va="top", linespacing=1.45)
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("heat", HEAT), vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            v = share[i, j]
            ax.text(j, i, f"{v:.0f}%\n({int(counts[i, j])})", ha="center", va="center", fontsize=11,
                    fontweight="bold" if i == j else "normal", color="white" if v > 50 else INK, linespacing=1.3)
    ax.set_xticks(range(4), SHORT)
    ax.set_yticks(range(4), SHORT)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, 4), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0, labelcolor=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Model's answer")
    ax.set_ylabel("True category")
    return save(fig, "4_where_mistakes_go.png")


def graph_slice29_every_person():
    """All slice-29 pictures, one per person, grouped by category, to show that slice 29 is the same brain level
    in everyone. Each picture is the file the project uses for that person; the small number is the person."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size, bold=False):
        for name in (("segoeuib.ttf", "Arial Bold.ttf") if bold else ("segoeui.ttf", "Arial.ttf")):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
        return ImageFont.load_default()

    images = pd.read_csv(os.path.join(DATA_DIR, "all_images.csv"), dtype={"Person": "Int64", "Slice": "Int64"})
    used = images[images["Slice"] == SLICE_USED]
    cols, w, h, gap, margin, group_head = 20, 88, 104, 6, 30, 46
    groups = [(c, used[used["Category"] == c].sort_values("Person")) for c in CATEGORIES]
    rows_of = lambda g: -(-len(g) // cols)
    width = 2 * margin + cols * w + (cols - 1) * gap
    caption = ("Each picture is the same horizontal cut (number 99 of 176) of that person's original 3D scan, taken after "
               "all scans were aligned to the same standard brain, so it is the same height in everyone. The pictures "
               "still differ because brains differ: the size of the dark ventricles (larger with age and dementia), the "
               "folds, and the brightness (each picture is scaled to its own brightest point). The small number is the "
               "person.")
    small = font(20)
    lines, line = [], ""
    for word in caption.split():
        longer = f"{line} {word}".strip()
        if small.getlength(longer) > width - 2 * margin:
            lines.append(line)
            line = word
        else:
            line = longer
    lines.append(line)
    top = 72 + 26 * len(lines) + 24
    height = top + sum(group_head + rows_of(g) * (h + gap) for _, g in groups) + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), f"Slice {SLICE_USED} of every person: all {len(used)} pictures used", font=font(34, True),
              fill=INK)
    for k, text in enumerate(lines):
        draw.text((margin, 72 + 26 * k), text, font=small, fill=INK_2)
    y = top
    for category, g in groups:
        draw.text((margin, y + 8), f"{category} ({len(g)} people)", font=font(22, True), fill=INK)
        y += group_head
        for k, r in enumerate(g.itertuples()):
            x0, y0 = margin + (k % cols) * (w + gap), y + (k // cols) * (h + gap)
            pic = Image.open(os.path.join(DATASET_DIR, r.Category, r.File)).convert("RGB").resize((w, h), Image.LANCZOS)
            canvas.paste(pic, (x0, y0))
            draw.text((x0 + 4, y0 + 2), str(r.Person), font=font(13), fill="#c3c2b7")
        y += rows_of(g) * (h + gap)
    path = os.path.join(GRAPHS_DIR, "5_slice29_every_person.png")
    canvas.save(path)
    print(f"Saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Split tables (which pictures were training or test)
# ---------------------------------------------------------------------------
def load_splits():
    """The 7 split files in one table: Split, Category, Person, File, Role, Trial, and Result ("right" or
    "wrong") for each trial's test pictures, from that trial's CSV (its rows are in the same order)."""
    parts = []
    for t in range(1, NUM_TRIALS + 1):
        s = pd.read_csv(os.path.join(SPLITS_DIR, f"trial_{t}_split.csv")).assign(Trial=t, Result="")
        df = read_trial_csv(os.path.join(TRIALS_DIR, f"trial_{t}_mri_results.csv"))
        test = (s["Role"] == ROLE_TEST).to_numpy()
        assert (s.loc[test, "Category"].map(CATEGORIES.index).to_numpy() + 1 == df["Actual #"].to_numpy()).all(), \
            f"trial {t}: test pictures don't match the CSV rows"
        s.loc[test, "Result"] = np.where(df["Correct"].to_numpy() == 1, "right", "wrong")
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def split_counts(splits):
    """Exact training / test counts of every trial, per category and in total."""
    rows = []
    for t, s in splits.groupby("Trial"):
        for name in [*CATEGORIES, "Total"]:
            sub = s if name == "Total" else s[s["Category"] == name]
            test = sub["Role"] == ROLE_TEST
            right = int((test & (sub["Result"] == "right")).sum())
            rows.append({"Trial": t, "Category": name, "Pictures used": len(sub),
                         "Training pictures": int((~test).sum()),
                         "Test pictures": int(test.sum()),
                         "Test predicted correctly": right,
                         "Test predicted incorrectly": int(test.sum()) - right,
                         "Share of test predicted correctly": right / int(test.sum())})
    return pd.DataFrame(rows)


def times_tested(splits):
    """Per category: test answers and training uses over all trials, and how many trials each person was tested in."""
    per_person = splits.assign(Tested=splits["Role"] == ROLE_TEST).groupby(["Category", "Person"])["Tested"].sum()
    rows = []
    for name in [*CATEGORIES, "Total"]:
        sub = splits if name == "Total" else splits[splits["Category"] == name]
        times = per_person if name == "Total" else per_person.loc[name]
        answers = int((sub["Role"] == ROLE_TEST).sum())
        right = int((sub["Result"] == "right").sum())
        row = {"Category": name, "People": len(times),
               f"Test answers ({NUM_TRIALS} trials)": answers,
               "Predicted correctly": right,
               "Predicted incorrectly": answers - right,
               "Share predicted correctly": right / answers,
               f"Training uses ({NUM_TRIALS} trials)": int((sub["Role"] != ROLE_TEST).sum()),
               "People tested at least once": int((times > 0).sum())}
        rows.append(row)
    return pd.DataFrame(rows)


def pictures_by_trial(splits):
    """One row per picture used: its role in each trial and how many trials it was a test picture in."""
    shown = splits.assign(Shown=np.where(splits["Role"] == ROLE_TEST, "test: " + splits["Result"], splits["Role"]))
    wide = shown.pivot(index=["Category", "Person", "File"], columns="Trial", values="Shown")
    wide.columns = [f"Trial {t}" for t in wide.columns]
    wide = wide.reset_index()
    wide.insert(2, "Slice", SLICE_USED)
    trial_cols = [f"Trial {t}" for t in range(1, NUM_TRIALS + 1)]
    wide["Times tested"] = wide[trial_cols].apply(lambda col: col.str.startswith(ROLE_TEST)).sum(axis=1)
    wide["Times predicted correctly"] = (wide[trial_cols] == f"{ROLE_TEST}: right").sum(axis=1)
    order = {c: i for i, c in enumerate(CATEGORIES)}
    return wide.sort_values(["Category", "Person"], key=lambda col: col.map(order) if col.name == "Category" else col,
                            ignore_index=True)


# ---------------------------------------------------------------------------
# Excel workbook
# ---------------------------------------------------------------------------
def clean_note(value):
    """Drop cells that are only an explanatory note in brackets, such as '(each column = ...)'.
    Labels with an abbreviation in brackets, such as 'Precision (PPV)' or '... (TP)', are kept."""
    if isinstance(value, str) and re.fullmatch(r"\(.*\)", value.strip()):
        return None
    return value


def space_stages(text):
    """'VeryMildDemented' -> 'Very Mild Demented', and the same for the other three stage names (titles only)."""
    for old, new in (("VeryMildDemented", "Very Mild Demented"), ("NonDemented", "Non Demented"),
                     ("ModerateDemented", "Moderate Demented"), ("MildDemented", "Mild Demented")):
        text = text.replace(old, new)
    return text


def readable(value):
    """Header text with spaces instead of underscores, so Excel can wrap it:
    'P_Value_NonDemented___Control_V_1' -> 'P Value NonDemented - Control V 1'."""
    if isinstance(value, str):
        return space_stages(value.replace("___", " - ").replace("_", " "))
    return value


def write_workbook(summary, splits, graphs):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill

    bold, fill = Font(bold=True), PatternFill("solid", fgColor="DDEBF7")
    right_fill, wrong_fill = PatternFill("solid", fgColor="E2EFDA"), PatternFill("solid", fgColor="FCE4D6")

    def header(ws, row):
        for cell in ws[row]:
            if cell.value is not None:
                cell.font, cell.fill = bold, fill

    def num(v):
        if v in ("", "inf", "-inf"):
            return None if v == "" else v
        try:
            f = float(v)
            return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
        except ValueError:
            return v

    def put(ws, df, percent_cols=()):
        """Append a header row and df's rows at the bottom of ws. Headers are shown with spaces, wrapped."""
        ws.append([str(c).replace("_", " ").replace("90pct", "90%") for c in df.columns])
        header(ws, ws.max_row)
        for cell in ws[ws.max_row]:
            cell.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        ws.row_dimensions[ws.max_row].height = 45
        first = ws.max_row + 1
        for row in df.itertuples(index=False):
            ws.append([None if pd.isna(v) else v for v in row])
        for j, col in enumerate(df.columns, start=1):
            if col in percent_cols:
                for r in range(first, ws.max_row + 1):
                    ws.cell(r, j).number_format = "0.0%"

    def table(title, df, percent_cols=(), widths=None):
        ws = wb.create_sheet(title)
        put(ws, df, percent_cols)
        for j, col in enumerate(df.columns, start=1):
            longest_word = max(len(w) for w in str(col).replace("_", " ").split())
            ws.column_dimensions[ws.cell(1, j).column_letter].width = (widths or {}).get(col, max(8, longest_word + 3))
        ws.freeze_panes = "B2"
        return ws

    tt = times_tested(splits)
    wb = Workbook()
    ws = wb.active
    ws.title = "Split counts"
    for i, df in enumerate([split_counts(splits), tt]):
        if i:
            ws.append([])
        put(ws, df, percent_cols=("Share of test predicted correctly", "Share predicted correctly"))
    for j in range(1, ws.max_column + 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 20 if j <= 2 else 15

    ws = table("Pictures (train or test)", pictures_by_trial(splits),
               widths={"Category": 16.5, "Person": 6.66, "Slice": 4.83, "File": 10.33, "Times tested": 6.16,
                       "Times predicted correctly": 13.66, **{f"Trial {t}": 9.66 for t in range(1, NUM_TRIALS + 1)}})
    fills = {f"{ROLE_TEST}: right": right_fill, f"{ROLE_TEST}: wrong": wrong_fill}
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            if cell.value in fills:
                cell.fill = fills[cell.value]
    ws.freeze_panes = "E2"

    trial_widths = [32.83, 20.66, 15.83, 16.5, 17.0, 14.5, 17.5, 20.33, 10.0, 10.0, 20.0]   # as set by hand in Trial 1
    for t in range(1, NUM_TRIALS + 1):
        ws = wb.create_sheet(f"Trial {t}")
        with open(os.path.join(TRIALS_DIR, f"trial_{t}_mri_results.csv"), newline="") as f:
            for i, row in enumerate(csv.reader(f)):
                cells = [row[0]] + [num(v) for v in row[1:]] if i and row and row[0].isdigit() else [num(v) for v in row]
                if i and row and row[0] == "#":                 # the picture list at the end of the sheet
                    ws.append(["Which picture each row is (# = the row number of the test results at the top)"])
                    ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
                    ws.row_dimensions[ws.max_row].height = 18
                is_header = bool(row) and row[0] in ("#", "Metric", "Split", "Confusion matrix")
                if is_header:
                    cells = [readable(v) for v in cells]
                    if i == 0:                                  # the title row of the test results
                        cells = ["Correct (0 = incorrect, 1 = correct)" if v == "Correct" else v for v in cells]
                ws.append([clean_note(v) for v in cells])
                if is_header:                                   # wrapped, tall enough for the longest header
                    header(ws, ws.max_row)
                    lines = 1
                    for cell, width in zip(ws[ws.max_row], trial_widths):
                        cell.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
                        if isinstance(cell.value, str):
                            lines = max(lines, -(-len(cell.value) // max(width - 3, 1)))
                    ws.row_dimensions[ws.max_row].height = 15 * lines
        ws.freeze_panes = "A2"
        for col, w in zip("ABCDEFGHIJK", trial_widths):
            ws.column_dimensions[col].width = w

    shown = summary.rename(columns=lambda c: space_stages(c))
    table("Summary", shown, percent_cols=[space_stages(c) for c in PERCENT_COLS],
          widths={space_stages(c): 14 for c in RECALL_COLS})

    ws = wb.create_sheet("Graphs")
    row = 1
    for path in graphs:
        img = XLImage(path)
        width = 1500 if "slice29_every_person" in path else 900
        img.width, img.height = width, int(width * img.height / img.width)
        ws.add_image(img, f"A{row}")
        row += img.height // 20 + 3
    wb.save(WORKBOOK)
    print(f"Saved: {WORKBOOK} (tabs: {', '.join(wb.sheetnames)})")


def main():
    if os.path.exists(WORKBOOK) and os.environ.get("OVERWRITE") != "1":
        raise SystemExit(f"Stopped: {WORKBOOK} already exists (the workbook handed in on Nov 16). Nothing was changed.\n"
                         "To replace it on purpose: OVERWRITE=1 .venv/bin/python code/KAGGLE/step3_report.py")
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    summary = make_summary()
    ds = pd.read_csv(os.path.join(DATA_DIR, "dataset_summary.csv"))
    splits = load_splits()
    test_counts = ds["Test people per trial"].iloc[:4].astype(int).tolist()
    graphs = [graph_dataset(ds),
              graph_accuracy(summary, int(ds["Test people per trial"].iloc[-1]), test_counts[0]),
              graph_recall(summary, test_counts),
              graph_confusion(),
              os.path.join(DATA_DIR, "one_person_32_slices.png"),
              graph_slice29_every_person()]
    write_workbook(summary, splits, graphs)

    show = ["Trial", "Epochs", "Accuracy", *RECALL_COLS, "Macro_F1", "Balanced_Accuracy"]
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(summary[show].to_string(index=False))


if __name__ == "__main__":
    main()
