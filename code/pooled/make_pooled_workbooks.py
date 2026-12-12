"""
The pooled results workbooks (added 2026-12-10)
================================================
Reads the saved answers of code/pooled/train_pooled.py (SAMPLE/NACC/runs/pooled_v2/) and writes
  results/2_class/NeuroScan_2class_<input>.xlsx      8 workbooks (3D and the 7 slice heights), CDR 0 vs CDR 0.5+
  results/4_stages/NeuroScan_4stages_<input>.xlsx    8 workbooks, CDR 0 / 0.5 / 1 / 2+
  results/summary/NeuroScan_summary.xlsx             all 16 side by side, 3D against each slice height, slice height,
                                                     results by sample
  results/summary/NeuroScan_categories_2class.xlsx   share predicted correctly per category: per workbook, 2D vs 3D,
  results/summary/NeuroScan_categories_4stages.xlsx  whole project
Every number is a plain number (General format, 0-1 for shares and probabilities) so Excel formulas work on it.
No person IDs or person details are written; rows are numbered 1..N.
Probabilities: the network's scores calibrated on the validation people only (one temperature and one per-class
offset minimizing the same class-weighted cross-entropy loss used in training, then softmax). Test people are never
used to set calibration. The predicted category is always the one with the highest probability.
USAGE: .venv/bin/python code/pooled/make_pooled_workbooks.py [--runs <folder>] [--out <folder>]
"""
import argparse
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.drawing.image import Image as XLImage  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from scipy import optimize, stats  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=os.path.join(PROJECT, "SAMPLE", "NACC", "runs", "pooled_v2"))
ap.add_argument("--out", default=os.path.join(PROJECT, "results"))
ARGS = ap.parse_args()
RUNS, RES = ARGS.runs, ARGS.out

HEIGHTS = [59, 69, 79, 89, 99, 109, 119]
INPUTS = ["3d"] + [f"z{h}" for h in HEIGHTS]
INPUT_NAME = {"3d": "3D whole brain", **{f"z{h}": f"2D slice z {h}" for h in HEIGHTS}}
SEEDS = [42 * t for t in range(1, 8)]
SAMPLES = ["NACC SCAN (3T)", "NACC older (1.5T and 3T)", "OASIS-1 (1.5T)"]
TASKS = {
    "2class": dict(folder="2_class", tag="2class", title="CDR 0 vs CDR 0.5+",
                   names=["NonDemented (CDR 0)", "Demented (CDR 0.5+)"], chance=0.5),
    "4class": dict(folder="4_stages", tag="4stages", title="4 stages: CDR 0 / 0.5 / 1 / 2+",
                   names=["NonDemented (CDR 0)", "VeryMildDemented (CDR 0.5)", "MildDemented (CDR 1)",
                          "ModerateDemented (CDR 2+)"], chance=0.25),
}
TEST_OVER_TRAIN = 0.20 / 0.64          # Nadeau-Bengio correction: test share / training share of every split
BOLD, HEAD_FILL = Font(bold=True), PatternFill("solid", fgColor="DDEBF7")


# ------------------------------------------------------------------ numbers
def softmax(S):
    e = np.exp(S - S.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def calibrate(S, y, K):
    """Temperature T and per-class offset b minimizing class-weighted cross-entropy loss on validation people only."""
    counts = np.bincount(y, minlength=K)
    sw = (len(y) / (K * np.maximum(counts, 1)))[y]

    def loss(params):
        T = np.exp(params[0])
        b = np.concatenate([[0.0], params[1:]])
        Z = S / T + b
        m = Z.max(1, keepdims=True)
        logp = Z - m - np.log(np.exp(Z - m).sum(1, keepdims=True))
        return float(-np.mean(sw * logp[np.arange(len(y)), y]) + 1e-4 * np.sum(b ** 2))

    res = optimize.minimize(loss, np.zeros(K), method="BFGS")
    return float(np.exp(res.x[0])), np.concatenate([[0.0], res.x[1:]])


def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    n1 = int((y == 1).sum())
    if n1 in (0, len(y)):
        return None
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def one_vs_rest(y, pred, c):
    tp = int(((pred == c) & (y == c)).sum())
    fp = int((pred == c).sum()) - tp
    fn = int((y == c).sum()) - tp
    return tp, fp, fn, len(y) - tp - fp - fn


def rates(tp, fp, fn, tn):
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    d = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / d if d else 0.0
    return sens, spec, prec, f1, mcc


def bal_acc(y, pred, K):
    return float(np.mean([(pred[y == c] == c).mean() for c in range(K) if (y == c).any()]))


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def box_numbers(v):
    v = np.asarray(v, float)
    return dict(Mean=v.mean(), SD=v.std(ddof=1) if len(v) > 1 else None, Minimum=v.min(),
                **{"Lower quartile": np.percentile(v, 25), "Median": np.median(v), "Upper quartile": np.percentile(v, 75)},
                Maximum=v.max())


def f(v):
    """A plain Python number (or text / empty) for a cell."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    return v


# ------------------------------------------------------------------ loading one run
def load_run(task, kind, trial):
    z = np.load(os.path.join(RUNS, task, kind, f"trial_{trial}.npz"))
    K = int(z["K"])
    T, b = calibrate(z["val_logits"], z["val_y"], K)
    P = softmax(z["test_logits"] / T + b)
    top = np.sort(P, 1)
    tie = top[:, -1] - top[:, -2] < 1e-12
    if tie.any():                       # equal highest probabilities: the lower category number gets 1e-12 more
        P[tie, P[tie].argmax(1)] += 1e-12
        P[tie] /= P[tie].sum(1, keepdims=True)
        print(f"  note: {task} {kind} trial {trial}: {int(tie.sum())} rows with equal highest probabilities")
    pred = P.argmax(1)
    top = np.sort(P, 1)
    assert (top[:, -1] > top[:, -2]).all(), "two equal highest probabilities"
    y = z["test_y"].astype(int)
    order = np.lexsort((z["test_idx"], y))                  # rows by actual category
    return dict(K=K, T=T, P=P[order], pred=pred[order], y=y[order], sample=z["test_sample"][order].astype(int),
                idx=z["test_idx"][order], chosen=int(z["chosen"]), val_loss=z["val_loss"], train_loss=z["train_loss"],
                n_fit=int(z["n_fit"]), n_val=int(z["n_val"]), n_test=int(z["n_test"]), seed=int(z["seed"]))


def trial_numbers(d, names):
    K, y, pred, P = d["K"], d["y"], d["pred"], d["P"]
    rec = [float((pred[y == c] == c).mean()) for c in range(K)]
    m = [rates(*one_vs_rest(y, pred, c)) for c in range(K)]
    r = {"Seed": d["seed"], "Chosen epoch": d["chosen"], "Temperature": d["T"], "Training people": d["n_fit"],
         "Validation people": d["n_val"], "Test people": d["n_test"], "Accuracy": float((pred == y).mean()),
         "Balanced accuracy": float(np.mean(rec))}
    for n, v in zip(names, rec):
        r[f"Recall {n}"] = v
    for n, v in zip(names, m):
        r[f"Precision {n}"] = v[2]
    r["Macro F1"] = float(np.mean([v[3] for v in m]))
    if K == 2:
        r["AUC"] = auc(y, P[:, 1])
    else:
        r["AUC (mean of one-vs-rest)"] = float(np.mean([a for a in (auc((y == c).astype(int), P[:, c]) for c in range(K))
                                                        if a is not None]))
        wrong = pred != y
        r["Errors off by one stage"] = float((np.abs(pred - y)[wrong] == 1).mean()) if wrong.any() else None
    for s, n in enumerate(SAMPLES):
        k = d["sample"] == s
        r[f"Balanced accuracy, {n}"] = bal_acc(y[k], pred[k], K) if k.any() else None
        r[f"Test people, {n}"] = int(k.sum())
    return r


# ------------------------------------------------------------------ writing
def style_header(ws, row):
    for c in ws[row]:
        if c.value is not None:
            c.font, c.fill = BOLD, HEAD_FILL
            c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")


def put(ws, header, rows, title=None):
    """Append an optional title line, a header row and rows; returns the row number of the header."""
    if title:
        ws.append([title])
        ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)
    ws.append(header)
    h = ws.max_row
    style_header(ws, h)
    for r in rows:
        ws.append([f(v) for v in r])
    return h


def put_df(ws, df, title=None):
    return put(ws, list(df.columns), df.itertuples(index=False), title)


def widths(ws, first=18, rest=14):
    for i in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(i)].width = first if i == 1 else rest


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def add_pictures(ws, figs, col="A"):
    row = 1
    for buf in figs:
        img = XLImage(buf)
        ws.add_image(img, f"{col}{row}")
        row += int(img.height / 20) + 3


def trial_sheet(wb, name, d, names):
    K, y, pred, P = d["K"], d["y"], d["pred"], d["P"]
    ws = wb.create_sheet(name)
    head = ["#", "Actual", "Actual #"] + [f"Probability {k + 1} {names[k]}" for k in range(K)] + \
           ["Predicted", "Predicted #", "Correct #", "Correct"]
    rows = []
    for i in range(len(y)):
        ok = int(pred[i] == y[i])
        rows.append([i + 1, names[y[i]], int(y[i]) + 1, *[float(p) for p in P[i]], names[pred[i]], int(pred[i]) + 1,
                     ok, "yes" if ok else "no"])
    put(ws, head, rows)
    ws.freeze_panes = "A2"
    ws.append([])
    conf = np.zeros((K, K), int)
    np.add.at(conf, (y, pred), 1)
    put(ws, ["Confusion matrix (rows = actual, columns = predicted)", *[f"Predicted {k + 1} {names[k]}" for k in range(K)],
             "Actual total"],
        [[f"Actual {k + 1} {names[k]}", *conf[k], conf[k].sum()] for k in range(K)]
        + [["Total predicted", *conf.sum(0), conf.sum()]])
    ws.append([])
    c4 = [one_vs_rest(y, pred, c) for c in range(K)]
    put(ws, ["Each category against the rest", *names],
        [["Correctly predicted as this category (TP)", *[c[0] for c in c4]],
         ["Wrongly predicted as this category (FP)", *[c[1] for c in c4]],
         ["This category, predicted as another (FN)", *[c[2] for c in c4]],
         ["Not this category, not predicted as it (TN)", *[c[3] for c in c4]],
         ["TP + FP + FN + TN", *[sum(c) for c in c4]],
         ["Total predicted as this category (TP + FP)", *[c[0] + c[1] for c in c4]]])
    ws.append([])
    ycount = [int((y == c).sum()) for c in range(K)]
    right = [int(conf[c, c]) for c in range(K)]
    # training and validation people per category: from the split, same counts as the run used
    split = SPLIT_COUNTS[(d["K"], d["seed"])]
    put(ws, ["Split", *names, "All categories"],
        [["People used", *[split["used"][c] for c in range(K)], sum(split["used"])],
         ["Training people", *[split["fit"][c] for c in range(K)], sum(split["fit"])],
         ["Validation people", *[split["val"][c] for c in range(K)], sum(split["val"])],
         ["Test people", *ycount, sum(ycount)],
         ["Test predicted correctly", *right, sum(right)],
         ["Test predicted incorrectly", *[a - b for a, b in zip(ycount, right)], sum(ycount) - sum(right)],
         ["Share of test predicted correctly", *[r / n if n else None for r, n in zip(right, ycount)],
          sum(right) / sum(ycount)]])
    ws.append([])
    m = [rates(*c) for c in c4]
    put(ws, ["Metric", *names],
        [["Sensitivity (Recall)", *[v[0] for v in m]], ["Specificity", *[v[1] for v in m]],
         ["Precision", *[v[2] for v in m]], ["F1 score", *[v[3] for v in m]], ["MCC", *[v[4] for v in m]]])
    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 30
    for i in range(3, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(i)].width = 18
    ws.column_dimensions[get_column_letter(4 + K)].width = 30
    return conf


def model_workbook(task, kind, runs):
    Q = TASKS[task]
    names, K = Q["names"], len(Q["names"])
    wb = Workbook()
    wb.remove(wb.active)
    conf_all = np.zeros((K, K), int)
    rows = []
    for t, d in enumerate(runs, 1):
        conf_all += trial_sheet(wb, f"Trial {t}", d, names)
        rows.append({"Trial": t, **trial_numbers(d, names)})
    sm = pd.DataFrame(rows)
    num = [c for c in sm.columns if c != "Trial"]
    full = pd.concat([sm, pd.DataFrame([{"Trial": "Mean", **sm[num].mean().to_dict()},
                                        {"Trial": "SD", **sm[num].std(ddof=1).to_dict()}])], ignore_index=True)
    ws = wb.create_sheet("Summary")
    put_df(ws, full)
    ws.freeze_panes = "B2"
    widths(ws, 10, 15)

    # Correlation: all 7 trials' test rows together, and per trial
    ws = wb.create_sheet("Correlation")
    Y = np.concatenate([d["y"] for d in runs]) + 1
    PR = np.concatenate([d["pred"] for d in runs]) + 1
    PP = np.concatenate([d["P"] for d in runs])
    EX = (PP * np.arange(1, K + 1)).sum(1)
    cols = {"Actual #": Y, "Predicted #": PR, **{f"Probability {k + 1}": PP[:, k] for k in range(K)}}
    if K > 2:
        cols["Expected stage (sum of stage # x probability)"] = EX
    keys = list(cols)
    put(ws, ["Correlation (CORREL), all 7 trials' test rows together", *keys],
        [[a, *[corr(cols[a], cols[b]) for b in keys]] for a in keys])
    ws.append([])
    put(ws, ["Each category against the rest: CORREL(is this category (1/0), its probability)", *names],
        [["All 7 trials", *[corr((Y == k + 1).astype(int), PP[:, k]) for k in range(K)]]]
        + [[f"Trial {t}", *[corr((d["y"] == k).astype(int), d["P"][:, k]) for k in range(K)]]
           for t, d in enumerate(runs, 1)])
    ws.append([])
    per = []
    for t, d in enumerate(runs, 1):
        ex = (d["P"] * np.arange(1, K + 1)).sum(1)
        per.append([f"Trial {t}", corr(d["y"], d["pred"]), corr(d["y"], ex) if K > 2 else corr(d["y"], d["P"][:, 1])])
    second = "CORREL(Actual #, Expected stage)" if K > 2 else "CORREL(Actual #, Probability 2)"
    h = put(ws, ["Per trial", "CORREL(Actual #, Predicted #)", second, "Excel check: CORREL(Actual #, Predicted #)"], per)
    for t, d in enumerate(runs, 1):
        n = len(d["y"])
        pc = get_column_letter(5 + K)
        ws.cell(h + t, 4).value = f"=CORREL('Trial {t}'!C2:C{n + 1},'Trial {t}'!{pc}2:{pc}{n + 1})"
    widths(ws, 44, 18)

    # T-tests: the 7 trials against guessing
    ws = wb.create_sheet("T-Tests")
    tests = [("Balanced accuracy", sm["Balanced accuracy"]), ("Accuracy", sm["Accuracy"]), ("Macro F1", sm["Macro F1"])]
    tests += [(f"Recall {n}", sm[f"Recall {n}"]) for n in names]
    out = []
    for name, v in tests:
        v = v.to_numpy(float)
        t_, p_ = stats.ttest_1samp(v, Q["chance"])
        out.append([name, v.mean(), v.std(ddof=1), Q["chance"], float(t_), 6, float(p_), int(p_ < 0.05)])
    put(ws, ["Score (7 trials)", "Mean", "SD", "Guessing", "t", "Degrees of freedom", "p (two-sided)",
             "Better than guessing (p < 0.05) # (1 = yes)"], out,
        title=f"One-sample t-test of the 7 trials against guessing ({Q['chance']}); same as Excel TTEST(trials, guessing, 2, 1)")
    ws.append([])
    h = put(ws, ["Trial", "Balanced accuracy", "Guessing"], [[t, b, Q["chance"]] for t, b in
                                                            zip(sm["Trial"], sm["Balanced accuracy"])],
            title="Data for the Excel check")
    ws.append(["Excel TTEST p", f"=TTEST(B{h + 1}:B{h + 7},C{h + 1}:C{h + 7},2,1)"])
    widths(ws, 34, 16)

    # Epochs
    ws = wb.create_sheet("Epochs")
    er = []
    for t, d in enumerate(runs, 1):
        vl = d["val_loss"]
        avg = np.full(len(vl), np.nan)
        avg[2:-2] = np.convolve(vl, np.ones(5) / 5, mode="valid")
        for e in range(len(vl)):
            ch = int(e + 1 == d["chosen"])
            er.append([t, e + 1, d["train_loss"][e], vl[e], avg[e], ch, "yes" if ch else ""])
    put(ws, ["Trial", "Epoch", "Training loss", "Validation loss", "Validation loss, 5-epoch average", "Chosen #",
             "Chosen"], er)
    ws.freeze_panes = "A2"
    widths(ws, 8, 16)

    # Graphs
    ws = wb.create_sheet("Graphs")
    figs = []
    title = f"{INPUT_NAME[kind]}: {Q['title']}"
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([f"Trial {t}" for t in sm["Trial"]], sm["Balanced accuracy"], color="#4C78A8")
    ax.axhline(Q["chance"], color="grey", ls="--", label=f"guessing ({Q['chance']})")
    ax.axhline(sm["Balanced accuracy"].mean(), color="#E45756", label="mean")
    ax.set_ylim(0, 1); ax.set_ylabel("Balanced accuracy (0-1)"); ax.legend(); ax.set_title(title)
    figs.append(png(fig))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [sm["Accuracy"], sm["Balanced accuracy"]] + [sm[f"Recall {n}"] for n in names]
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(data) + 1), ["Accuracy", "Balanced\naccuracy"] + [n.replace(" (", "\n(") for n in names],
                  fontsize=8)
    ax.axhline(Q["chance"], color="grey", ls="--")
    ax.set_ylim(0, 1); ax.set_ylabel("Share (0-1)"); ax.set_title("Box and whisker: the 7 trials")
    figs.append(png(fig))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(conf_all, cmap="Blues")
    for a in range(K):
        for b in range(K):
            ax.text(b, a, conf_all[a, b], ha="center", va="center",
                    color="white" if conf_all[a, b] > conf_all.max() / 2 else "black")
    short = [n.split(" (")[0] for n in names]
    ax.set_xticks(range(K), short, rotation=30); ax.set_yticks(range(K), short)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix, all 7 trials added up")
    figs.append(png(fig))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for t, d in enumerate(runs, 1):
        ep = np.arange(1, len(d["val_loss"]) + 1)
        ax.plot(ep, d["val_loss"], lw=1.5, label=f"Trial {t}: epoch {d['chosen']}")
        ax.plot(d["chosen"], d["val_loss"][d["chosen"] - 1], "o", color="black", ms=5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation loss"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Validation loss per epoch (dot = chosen epoch)")
    figs.append(png(fig))
    add_pictures(ws, figs)

    path = os.path.join(RES, Q["folder"], f"NeuroScan_{Q['tag']}_{kind}.xlsx")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb.save(path)
    return dict(task=task, kind=kind, summary=sm, path=path, conf=conf_all,
                cat_counts=[[(int(((d["y"] == c) & (d["pred"] == c)).sum()), int((d["y"] == c).sum()))
                             for c in range(K)] for d in runs])


# ------------------------------------------------------------------ summary workbooks
def nb_test(diff):
    """Paired t-test of the 7 matched trials, plain and with the Nadeau-Bengio correction for overlapping splits."""
    diff = np.asarray(diff, float)
    J, m, s = len(diff), diff.mean(), diff.std(ddof=1)
    t_plain, p_plain = stats.ttest_1samp(diff, 0.0)
    if s == 0:
        return m, float(t_plain), float(p_plain), None, None
    t_nb = m / np.sqrt((1 / J + TEST_OVER_TRAIN) * s ** 2)
    return m, float(t_plain), float(p_plain), float(t_nb), float(2 * stats.t.sf(abs(t_nb), J - 1))


def summary_workbook(books):
    area = pd.read_csv(os.path.join(RUNS, "slice_area_by_height.csv")).set_index("z")["Brain_voxels"]
    wb = Workbook()
    wb.remove(wb.active)
    ws = wb.create_sheet("All workbooks")
    rows = []
    for b in books:
        Q, sm = TASKS[b["task"]], b["summary"]
        r = {"Question": Q["title"], "Input": INPUT_NAME[b["kind"]], "Input type": "3D" if b["kind"] == "3d" else "2D",
             "Slice height (z)": None if b["kind"] == "3d" else int(b["kind"][1:]),
             "Brain area of the slice (voxels, OASIS-1 average)": None if b["kind"] == "3d" else area[int(b["kind"][1:])],
             "Guessing": Q["chance"], "Training people": sm["Training people"].iloc[0],
             "Validation people": sm["Validation people"].iloc[0], "Test people": sm["Test people"].iloc[0]}
        for c in ["Balanced accuracy", "Accuracy", "Macro F1", "AUC" if b["task"] == "2class" else "AUC (mean of one-vs-rest)"]:
            r[f"{c.split(' (')[0]}, mean"] = sm[c].mean()
            r[f"{c.split(' (')[0]}, SD"] = sm[c].std(ddof=1)
        for n in Q["names"]:
            r[f"Recall {n}, mean"] = sm[f"Recall {n}"].mean()
        for t in range(7):
            r[f"Trial {t + 1} balanced accuracy"] = sm["Balanced accuracy"].iloc[t]
        r["Workbook"] = os.path.relpath(b["path"], RES)
        rows.append(r)
    put_df(ws, pd.DataFrame(rows))
    ws.freeze_panes = "C2"
    widths(ws, 30, 15)

    for task, Q in TASKS.items():
        bk = {b["kind"]: b for b in books if b["task"] == task}
        if len(bk) < 8:
            continue
        ba = {k: bk[k]["summary"]["Balanced accuracy"].to_numpy(float) for k in INPUTS}
        mean2d = np.mean([ba[f"z{h}"] for h in HEIGHTS], axis=0)
        ws = wb.create_sheet(f"3D vs 2D {Q['tag']}")
        head = ["Trial", "Seed"] + [INPUT_NAME[k] for k in INPUTS] + ["2D, mean of the 7 heights"]
        h = put(ws, head, [[t + 1, SEEDS[t], *[ba[k][t] for k in INPUTS], mean2d[t]] for t in range(7)],
                title=f"Balanced accuracy per trial, {Q['title']} (same people in every column of a row)")
        ws.append([])
        out = []
        comps = [(INPUT_NAME[f"z{h_}"], ba[f"z{h_}"], 4 + HEIGHTS.index(h_)) for h_ in HEIGHTS] + \
                [("2D, mean of the 7 heights", mean2d, 11)]
        pvals = []
        for name, v, col in comps:
            m, tp, pp, tnb, pnb = nb_test(ba["3d"] - v)
            pvals.append(pnb if pnb is not None else 1.0)
            out.append([f"3D minus {name}", ba["3d"].mean(), v.mean(), m, tp, pp, tnb, pnb, col])
        # Holm: sort p, compare with 0.05 / (m - rank)
        order = np.argsort(pvals)
        holm = np.zeros(len(pvals), int)
        for rank, i in enumerate(order):
            if pvals[i] < 0.05 / (len(pvals) - rank):
                holm[i] = 1
            else:
                break
        h2 = put(ws, ["Comparison (7 matched trials)", "3D mean", "Other mean", "Mean difference", "Paired t", "p (paired t-test)",
                      "t, corrected for overlapping splits (Nadeau-Bengio)", "p, corrected", "Different after Holm # (1 = yes)",
                      "Excel check: TTEST(3D, other, 2, 1)"],
                 [r[:8] + [int(holm[i])] for i, r in enumerate(out)],
                 title="Paired t-tests: 3D against each slice height")
        c3 = get_column_letter(3)
        for i, r in enumerate(out):
            col = get_column_letter(r[8])
            ws.cell(h2 + 1 + i, 10).value = f"=TTEST({c3}{h + 1}:{c3}{h + 7},{col}{h + 1}:{col}{h + 7},2,1)"
        widths(ws, 34, 15)

        ws = wb.create_sheet(f"Slice height {Q['tag']}")
        hr = [[h_, area[h_], ba[f"z{h_}"].mean(), ba[f"z{h_}"].std(ddof=1)] for h_ in HEIGHTS]
        hh = put(ws, ["Slice height (z)", "Brain area of the slice (voxels, OASIS-1 average)", "Balanced accuracy, mean",
                      "Balanced accuracy, SD"], hr, title=f"Slice height, {Q['title']}")
        r_, p_ = stats.pearsonr([x[1] for x in hr], [x[2] for x in hr])
        ws.append([])
        ws.append(["Correlation of brain area with balanced accuracy (7 heights)", float(r_)])
        ws.append(["p", float(p_)])
        ws.append(["Excel check: CORREL", f"=CORREL(B{hh + 1}:B{hh + 7},C{hh + 1}:C{hh + 7})"])
        widths(ws, 40, 18)

        ws = wb.create_sheet(f"By sample {Q['tag']}")
        rows = []
        for k in INPUTS:
            sm = bk[k]["summary"]
            rows.append([INPUT_NAME[k], *[sm[f"Balanced accuracy, {s}"].mean() for s in SAMPLES],
                         *[sm[f"Test people, {s}"].mean() for s in SAMPLES]])
        put(ws, ["Input", *[f"Balanced accuracy, {s}" for s in SAMPLES], *[f"Test people per trial, {s}" for s in SAMPLES]],
            rows, title=f"Balanced accuracy of the test people of each sample (mean of 7 trials), {Q['title']}")
        widths(ws, 24, 18)

    ws = wb.create_sheet("Graphs")
    figs = []
    for task, Q in TASKS.items():
        bk = {b["kind"]: b for b in books if b["task"] == task}
        if len(bk) < 8:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.boxplot([bk[k]["summary"]["Balanced accuracy"] for k in INPUTS], showmeans=True)
        ax.set_xticks(range(1, 9), ["3D"] + [f"z {h}" for h in HEIGHTS])
        ax.axhline(Q["chance"], color="grey", ls="--", label="guessing")
        ax.set_ylim(0, 1); ax.set_ylabel("Balanced accuracy (0-1)"); ax.legend()
        ax.set_title(f"{Q['title']}: 3D and each slice height, 7 trials each")
        figs.append(png(fig))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = [area[h] for h in HEIGHTS]
        yv = [bk[f"z{h}"]["summary"]["Balanced accuracy"].mean() for h in HEIGHTS]
        ax.scatter(x, yv)
        for h, a, b in zip(HEIGHTS, x, yv):
            ax.annotate(f"z {h}", (a, b), textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.set_xlabel("Brain area of the slice (voxels)"); ax.set_ylabel("Balanced accuracy, mean of 7 trials")
        ax.set_title(f"{Q['title']}: brain area against balanced accuracy")
        figs.append(png(fig))
    add_pictures(ws, figs)
    path = os.path.join(RES, "summary", "NeuroScan_summary.xlsx")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb.save(path)
    return path


def category_workbook(task, books):
    Q = TASKS[task]
    names, K = Q["names"], len(Q["names"])
    bk = {b["kind"]: b for b in books if b["task"] == task}
    if len(bk) < 8:
        return None
    share = {k: np.array([[r / n for r, n in tr] for tr in bk[k]["cat_counts"]]) for k in INPUTS}   # (7, K)
    wb = Workbook()
    wb.remove(wb.active)

    ws = wb.create_sheet("Per workbook")
    rows = [[INPUT_NAME[k], "3D" if k == "3d" else "2D", t + 1, *share[k][t]] for k in INPUTS for t in range(7)]
    put(ws, ["Workbook (input)", "Input type", "Trial", *[f"Share correct, {n}" for n in names]], rows,
        title=f"Share of each category's test people predicted correctly, every workbook and trial ({Q['title']})")
    ws.append([])
    rows = []
    for k in INPUTS:
        tot = np.array(bk[k]["cat_counts"]).sum(0)     # (K, 2): right, total over 7 trials
        rows.append([INPUT_NAME[k], *[r / n for r, n in tot], *[int(r) for r, _ in tot], *[int(n) for _, n in tot]])
    put(ws, ["Workbook (input)", *[f"Share correct, {n}" for n in names], *[f"Correct, {n}" for n in names],
             *[f"Test answers, {n}" for n in names]], rows, title="All 7 trials added up, per workbook")
    widths(ws, 24, 16)

    ws = wb.create_sheet("2D vs 3D")
    s2d = np.mean([share[f"z{h}"] for h in HEIGHTS], axis=0)
    put(ws, ["Trial", *[f"3D, {n}" for n in names], *[f"2D (mean of 7 heights), {n}" for n in names]],
        [[t + 1, *share["3d"][t], *s2d[t]] for t in range(7)],
        title="Share predicted correctly per category, 3D against 2D (7 matched trials)")
    ws.append([])
    rows = []
    for c in range(K):
        for label, v in (("3D", share["3d"][:, c]), ("2D, mean of 7 heights", s2d[:, c]),
                         ("2D, all 49 runs", np.concatenate([share[f"z{h}"][:, c] for h in HEIGHTS]))):
            rows.append([names[c], label, len(v), *box_numbers(v).values()])
    put(ws, ["Category", "Group", "Values", "Mean", "SD", "Minimum", "Lower quartile", "Median", "Upper quartile",
             "Maximum"], rows, title="Box-and-whisker numbers")
    widths(ws, 30, 16)

    ws = wb.create_sheet("Whole project")
    allv = {c: np.concatenate([share[k][:, c] for k in INPUTS]) for c in range(K)}
    rows = []
    for c in range(K):
        tot = np.array([np.array(bk[k]["cat_counts"])[:, c].sum(0) for k in INPUTS]).sum(0)
        rows.append([names[c], int(tot[1]), int(tot[0]), tot[0] / tot[1], *box_numbers(allv[c]).values()])
    put(ws, ["Category", "Test answers (8 workbooks x 7 trials)", "Predicted correctly", "Share predicted correctly",
             "Mean of the 56 runs", "SD", "Minimum", "Lower quartile", "Median", "Upper quartile", "Maximum"], rows,
        title=f"Whole project, all 8 workbooks and 7 trials ({Q['title']})")
    widths(ws, 30, 16)

    ws = wb.create_sheet("Graphs")
    figs = []
    fig, ax = plt.subplots(figsize=(9, 4.5))
    pos, data, labels = [], [], []
    for c in range(K):
        for j, (lab, v) in enumerate((("3D", share["3d"][:, c]), ("2D", s2d[:, c]))):
            pos.append(c * 3 + j + 1)
            data.append(v)
            labels.append(f"{names[c].split(' (')[0]}\n{lab}")
    ax.boxplot(data, positions=pos, showmeans=True)
    ax.set_xticks(pos, labels, fontsize=7)
    ax.set_ylim(0, 1); ax.set_ylabel("Share predicted correctly (0-1)")
    ax.set_title(f"{Q['title']}: each category, 3D against 2D (7 trials)")
    figs.append(png(fig))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot([allv[c] for c in range(K)], showmeans=True)
    ax.set_xticks(range(1, K + 1), [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("Share predicted correctly (0-1)")
    ax.set_title("Whole project: each category over all 56 runs")
    figs.append(png(fig))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c in range(K):
        ax.scatter([i + 1 + (c - K / 2) * 0.08 for i in range(8) for _ in range(7)],
                   np.concatenate([share[k][:, c] for k in INPUTS]), s=12, label=names[c])
    ax.set_xticks(range(1, 9), ["3D"] + [f"z {h}" for h in HEIGHTS])
    ax.set_ylim(0, 1); ax.set_ylabel("Share predicted correctly (0-1)"); ax.legend(fontsize=7)
    ax.set_title("Every run, per category (scatter)")
    figs.append(png(fig))
    add_pictures(ws, figs)
    path = os.path.join(RES, "summary", f"NeuroScan_categories_{Q['tag']}.xlsx")
    wb.save(path)
    return path


# ------------------------------------------------------------------ split counts per category (from splits.npz)
def split_counts():
    z = np.load(os.path.join(RUNS, "splits.npz"))
    out = {}
    for K in (2, 4):
        y = (z["stage"] > 0).astype(int) if K == 2 else z["stage"].astype(int)
        for t, seed in enumerate(z["seeds"]):
            role = z["role"][t]
            out[(K, int(seed))] = {"used": [int((y == c).sum()) for c in range(K)],
                                   "fit": [int(((y == c) & (role == 0)).sum()) for c in range(K)],
                                   "val": [int(((y == c) & (role == 1)).sum()) for c in range(K)]}
    return out


SPLIT_COUNTS = None


def main():
    global SPLIT_COUNTS
    SPLIT_COUNTS = split_counts()
    books, missing = [], []
    for task in TASKS:
        for kind in INPUTS:
            files = [os.path.join(RUNS, task, kind, f"trial_{t}.npz") for t in range(1, 8)]
            have = [os.path.exists(p) for p in files]
            if not all(have):
                missing.append(f"{task} {kind}: {sum(have)} of 7 trials")
                continue
            runs = [load_run(task, kind, t) for t in range(1, 8)]
            if not ARGS.runs.endswith("_smoke"):
                for d in runs:                       # full runs: the test people must be the split's test people
                    sc = SPLIT_COUNTS[(d["K"], d["seed"])]
                    assert d["n_test"] == len(d["y"]) and d["n_fit"] == sum(sc["fit"]) and d["n_val"] == sum(sc["val"])
            b = model_workbook(task, kind, runs)
            print(f"{os.path.relpath(b['path'], PROJECT)}: balanced accuracy "
                  f"{b['summary']['Balanced accuracy'].mean():.3f} (SD {b['summary']['Balanced accuracy'].std(ddof=1):.3f})")
            books.append(b)
    if books:
        print(os.path.relpath(summary_workbook(books), PROJECT))
        for task in TASKS:
            p = category_workbook(task, books)
            if p:
                print(os.path.relpath(p, PROJECT))
    for m in missing:
        print("not built yet:", m)


if __name__ == "__main__":
    main()
