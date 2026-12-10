"""
The results workbooks, in the layout of the Kaggle workbook (NeuroScan_results_Kaggle.xlsx) (added 2026-11-29)
=========================================================================================================
One workbook per sample (NACC, OASIS-1), network input and question:
  3D      the whole-brain 3D network; its 7 trials differ by random seed (42, 84, ... 294)
  slices  the project's ResNet-18 on one slice; its 7 trials differ by slice height (z 59, 69, ... 119), seed 42
  questions: healthy (CDR 0) vs dementia (CDR 0.5+); the 4 stages (CDR 0 / 0.5 / 1 / 2+); for 3D also the first rule,
             healthy (CDR 0) vs dementia (CDR 1+) with the CDR 0.5 people left out
plus results/summary/NeuroScan_summary.xlsx with every workbook's results side by side.
Tabs: Split counts, People (train or test), Trial 1-7 (every test person; Confidence = the score of the predicted
category; Correct # = 1 for yes, 0 for no), Summary, Epochs (validation loss per epoch and the chosen epoch), Graphs.

How each answer is read: for every workbook the reading with the best HONEST validation score is used (the rule of
code/NACC/improve_findings.py, 2026-11-20): any cut-off is chosen on one half of the validation people and scored on the
other half, both ways round, 5 halvings, averaged over the 7 trials; the test people decide nothing. Readings:
  highest   the highest score wins
  shift     the scores are calibrated (a fixed bonus per category, chosen on the validation people); the workbook stores
            the calibrated scores, so the highest calibrated score gives the answer
  ordinal   4 stages only: expected stage = sum of stage number x score, cut at 3 points chosen on the validation people
Person numbers are given per stage, in the same order in every workbook of a sample; NACC IDs are never written.
Reads the saved answers of the runs (val_predictions.csv / test_predictions.csv or scores.npz) listed in SPECS.
USAGE: .venv/bin/python code/general/make_workbooks.py
"""
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl import Workbook, load_workbook  # noqa: E402
from openpyxl.drawing.image import Image as XLImage  # noqa: E402
from openpyxl.styles import Alignment, Font  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(PROJECT, "results")
RUNS_NACC = os.path.join(PROJECT, "SAMPLE", "NACC", "runs")                 # NACC answers (per person, private)
RUNS_OASIS = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "runs")             # OASIS-1 answers
NACC_PEOPLE = os.path.join(PROJECT, "SAMPLE", "NACC", "by_cut", "splits", "trial_1_split.csv")
OASIS_SESSIONS = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "oasis1_sessions.csv")
SLICE_AREA = os.path.join(PROJECT, "SAMPLE", "OASIS-1", "tables", "slice_anatomy.csv")
KAGGLE_BOOK = os.path.join(RES, "KAGGLE", "NeuroScan_results_Kaggle.xlsx")
OUT = {"NACC": os.path.join(RES, "NACC"), "OASIS-1": os.path.join(RES, "OASIS-1")}
SUMMARY = os.path.join(RES, "summary", "NeuroScan_summary.xlsx")

STAGES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
CDR = {"NonDemented": "CDR 0", "VeryMildDemented": "CDR 0.5", "MildDemented": "CDR 1", "ModerateDemented": "CDR 2+"}
FILE_ORDER = {"Q2": ["Healthy", "Dementia"], "Q4": ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]}
QUESTIONS = {
    "Q2old": dict(base="Q2", tag="CDR0_vs_CDR1plus", title="healthy (CDR 0) vs dementia (CDR 1+), CDR 0.5 left out",
                  names=["Healthy (CDR 0)", "Dementia (CDR 1+)"], keep=lambda s: s != "VeryMildDemented", chance=0.5),
    "Q2": dict(base="Q2", tag="CDR0_vs_CDR0.5plus", title="healthy (CDR 0) vs dementia (CDR 0.5+)",
               names=["Healthy (CDR 0)", "Dementia (CDR 0.5+)"], keep=lambda s: True, chance=0.5),
    "Q4": dict(base="Q4", tag="4_stages", title="4 stages (CDR 0 / 0.5 / 1 / 2+)",
               names=[f"{s} ({CDR[s]})" for s in STAGES], keep=lambda s: True, chance=0.25),
}
HEIGHTS = [59, 69, 79, 89, 99, 109, 119]
SEEDS = [42 * t for t in range(1, 8)]


def runs_3d(folder, q, sub=""):
    return [(f"Trial {t}", f"seed {SEEDS[t - 1]}", os.path.join(folder, sub, f"trial_{t}", q, "3d_lr1e-4")) for t in range(1, 8)]


def runs_slices(folder, q, sub=""):
    return [(f"Trial {i + 1}", f"z {h}", os.path.join(folder, sub, "trial_1", q, f"2d_z{h}")) for i, h in enumerate(HEIGHTS)]


SPECS = [  # (sample, input, question, runs)
    ("NACC", "3D", "Q2old", runs_3d(os.path.join(RUNS_NACC, "combo_test"), "Q2")),
    ("NACC", "3D", "Q2", runs_3d(os.path.join(RUNS_NACC, "headline_cdr05"), "Q2")),
    ("NACC", "3D", "Q4", runs_3d(os.path.join(RUNS_NACC, "improve_test"), "Q4")),
    ("NACC", "slices", "Q2", runs_slices(os.path.join(RUNS_NACC, "headline_cdr05"), "Q2")),
    ("NACC", "slices", "Q4", runs_slices(os.path.join(RUNS_NACC, "heights_q4"), "Q4")),
    ("OASIS-1", "3D", "Q2old", runs_3d(os.path.join(RUNS_OASIS, "whole_brain_3D_all_people"), "Q2", "runs")),
    ("OASIS-1", "3D", "Q2", runs_3d(os.path.join(RUNS_OASIS, "whole_brain_3D_all_people_cdr05"), "Q2", "runs")),
    ("OASIS-1", "3D", "Q4", runs_3d(os.path.join(RUNS_OASIS, "whole_brain_3D_all_people"), "Q4", "runs")),
    ("OASIS-1", "slices", "Q2", runs_slices(os.path.join(RUNS_OASIS, "slice_heights_all_people"), "Q2", "runs")),
    ("OASIS-1", "slices", "Q4", runs_slices(os.path.join(RUNS_OASIS, "slice_heights_all_people"), "Q4", "runs")),
]


# ------------------------------------------------------------------ people
def people(sample):
    """Every person of the sample with their stage and their number (per stage, sorted by ID)."""
    if sample == "NACC":
        d = pd.read_csv(NACC_PEOPLE)[["Category", "Person"]].rename(columns={"Category": "Stage"})
    else:
        s = pd.read_csv(OASIS_SESSIONS)
        s = s[(s["mr_number"] == 1) & s["cdr"].notna()]
        stage = {0.0: "NonDemented", 0.5: "VeryMildDemented", 1.0: "MildDemented", 2.0: "ModerateDemented", 3.0: "ModerateDemented"}
        d = pd.DataFrame({"Stage": s["cdr"].map(stage), "Person": s["subject_id"]})
    d["Person"] = d["Person"].astype(str)
    d["_o"] = d["Stage"].map(STAGES.index)
    d = d.sort_values(["_o", "Person"]).drop(columns="_o").reset_index(drop=True)
    d["Number"] = d.groupby("Stage").cumcount() + 1
    return d


# ------------------------------------------------------------------ loading the saved answers
def load(folder, q):
    """Validation and test people with their scores (log of the network's probabilities, in the file's class order)."""
    if os.path.exists(os.path.join(folder, "scores.npz")):
        z = np.load(os.path.join(folder, "scores.npz"))
        k = int(z["chosen"]) - 1
        f = lambda L: L - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)) - L.max(1, keepdims=True)  # noqa: E731
        return dict(vp=z["val_person"].astype(str), vy=z["val_y"].astype(int), v=f(z["val_logits"][k].astype(np.float64)),
                    tp=z["test_person"].astype(str), ty=z["test_y"].astype(int), t=f(z["test_logits"][k].astype(np.float64)),
                    epoch=int(z["chosen"]))
    cols = FILE_ORDER[QUESTIONS[q]["base"]]
    out = {}
    for key, name in (("v", "val_predictions.csv"), ("t", "test_predictions.csv")):
        d = pd.read_csv(os.path.join(folder, name))
        out[key] = np.log(np.clip(d[cols].to_numpy(np.float64), 1e-300, None))
        out[key + "y"] = d["True_class"].map(cols.index).to_numpy().astype(int)
        out[key + "p"] = d["Person"].astype(str).to_numpy()
    out["epoch"] = json.load(open(os.path.join(folder, "result.json")))["Chosen_epoch"]
    return out


def val_curve(folder):
    """Validation loss per epoch (curve.csv, or val_loss in scores.npz) and its 5-epoch average, as the runs chose the epoch."""
    if os.path.exists(os.path.join(folder, "curve.csv")):
        loss = pd.read_csv(os.path.join(folder, "curve.csv"))["Validation_Loss"].to_numpy(np.float64)
    else:
        loss = np.load(os.path.join(folder, "scores.npz"))["val_loss"].astype(np.float64)
    avg = np.full(len(loss), np.nan)
    if len(loss) >= 5:
        avg[2:-2] = np.convolve(loss, np.ones(5) / 5, mode="valid")
    return loss, avg


# ------------------------------------------------------------------ the readings (as code/NACC/improve_findings.py)
def softmax(S):
    e = np.exp(S - S.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ba(y, pred, K):
    return float(np.mean([(pred[y == c] == c).mean() for c in range(K) if (y == c).any()]))


def fit(rule, S, y, base):
    K = S.shape[1]
    if rule == "highest":
        return None
    if rule == "shift" and K == 2:
        p = softmax(S)[:, 1]
        s = np.unique(p)
        cuts = np.concatenate([[0.0], (s[:-1] + s[1:]) / 2, [1.0]])
        vb = np.array([ba(y, (p >= c).astype(int), 2) for c in cuts])
        best = cuts[vb == vb.max()]
        return ("cut", float(best[np.argmin(np.abs(best - 0.5))]))
    if rule == "shift":
        ref = FILE_ORDER["Q4"].index("NonDemented")
        b = np.zeros(K)
        cur = ba(y, (S + b).argmax(1), K)
        for _ in range(4):
            moved = False
            for k in range(K):
                if k == ref:
                    continue
                others = np.delete(S + b, k, axis=1).max(1)
                sw = np.unique(others - S[:, k])
                if len(sw) > 200:
                    sw = np.unique(np.quantile(sw, np.linspace(0, 1, 200)))
                cands = np.concatenate([[sw[0] - 1], (sw[:-1] + sw[1:]) / 2, [sw[-1] + 1]])
                sc = []
                for c in cands:
                    bb = b.copy()
                    bb[k] = c
                    sc.append(ba(y, (S + bb).argmax(1), K))
                sc = np.array(sc)
                top = cands[sc == sc.max()]
                c = top[np.argmin(np.abs(top - b[k]))]
                if sc.max() > cur + 1e-12:
                    b[k], cur, moved = c, sc.max(), True
            if not moved:
                break
        return ("bonus", b)
    sev = np.array([STAGES.index(c) for c in FILE_ORDER["Q4"]])
    s = (softmax(S) * sev).sum(1)
    cuts = np.array([0.5, 1.5, 2.5])
    pred = lambda cc: np.argsort(sev)[(s[:, None] > cc).sum(1)]  # noqa: E731
    cur = ba(y, pred(cuts), K)
    for _ in range(4):
        moved = False
        for j in range(3):
            lo, hi = (cuts[j - 1] if j else -1.0), (cuts[j + 1] if j < 2 else 4.0)
            u = np.unique(s[(s > lo) & (s < hi)])
            if len(u) > 200:
                u = np.unique(np.quantile(u, np.linspace(0, 1, 200)))
            cands = np.concatenate([[(lo + u[0]) / 2] if len(u) else [], (u[:-1] + u[1:]) / 2, [(u[-1] + hi) / 2] if len(u) else []])
            if not len(cands):
                continue
            sc = []
            for c in cands:
                cc = cuts.copy()
                cc[j] = c
                sc.append(ba(y, pred(cc), K))
            sc = np.array(sc)
            top = cands[sc == sc.max()]
            c = top[np.argmin(np.abs(top - cuts[j]))]
            if sc.max() > cur + 1e-12:
                cuts[j], cur, moved = c, sc.max(), True
        if not moved:
            break
    return ("cuts", cuts)


def expected_stage(S):
    sev = np.array([STAGES.index(c) for c in FILE_ORDER["Q4"]])
    return (softmax(S) * sev).sum(1)


def apply(rule, params, S):
    if rule == "highest":
        return S.argmax(1)
    if params[0] == "cut":
        return (softmax(S)[:, 1] >= params[1]).astype(int)
    if params[0] == "bonus":
        return (S + params[1]).argmax(1)
    sev = np.array([STAGES.index(c) for c in FILE_ORDER["Q4"]])
    return np.argsort(sev)[(expected_stage(S)[:, None] > params[1]).sum(1)]


def honest(rule, S, y):
    K = S.shape[1]
    if rule == "highest":
        return ba(y, S.argmax(1), K)
    scores = []
    for r in range(5):
        rng = np.random.RandomState(100 + r)
        half = np.zeros(len(y), bool)
        for c in range(K):
            idx = np.where(y == c)[0]
            half[rng.permutation(idx)[:len(idx) // 2]] = True
        for a, b in ((half, ~half), (~half, half)):
            scores.append(ba(y[b], apply(rule, fit(rule, S[a], y[a], None), S[b]), K))
    return float(np.mean(scores))


def stored_scores(rule, params, S):
    """The scores written to the workbook: calibrated for 'shift', so the highest one is the answer."""
    if rule == "shift" and params[0] == "cut":
        c = min(max(params[1], 1e-12), 1 - 1e-12)
        return softmax(S + np.array([0.0, -np.log(c / (1 - c))]))
    if rule == "shift":
        return softmax(S + params[1])
    return softmax(S)


def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    n1 = int((y == 1).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


# ------------------------------------------------------------------ one workbook
def display_index(q):
    """File class index -> display index (display order: Healthy/Dementia, or the 4 stages from CDR 0 up)."""
    if QUESTIONS[q]["base"] == "Q2":
        return np.array([0, 1])
    return np.array([STAGES.index(c) for c in FILE_ORDER["Q4"]])


def style(ws, widths=None):
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for i, col in enumerate(ws.columns, 1):
        ws.column_dimensions[get_column_letter(i)].width = (widths or {}).get(i, 16)
    ws.freeze_panes = "A2"


def add_df(wb, title, df, widths=None):
    ws = wb.create_sheet(title)
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v) for v in row])
    for i, name in enumerate(df.columns, 1):
        if name == "Confidence":
            for (cell,) in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                cell.number_format = "0.00%"
    style(ws, widths)
    return ws


def graph_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def build(sample, kind, q, runs, everyone):
    Q = QUESTIONS[q]
    K = len(Q["names"])
    loaded = [load(f, q) for _, _, f in runs]
    rules = ["highest", "shift"] + (["ordinal"] if K == 4 else [])
    hv = {r: float(np.mean([honest(r, d["v"], d["vy"]) for d in loaded])) for r in rules}
    rule = max(rules, key=lambda r: (round(hv[r], 12), -rules.index(r)))
    di = display_index(q)
    stage_of = dict(zip(everyone["Person"], everyone["Stage"]))
    number_of = dict(zip(everyone["Person"], everyone["Number"]))
    pool = everyone[everyone["Stage"].map(Q["keep"])]
    label_of = (lambda s: 0 if s == "NonDemented" else 1) if Q["base"] == "Q2" else STAGES.index

    split_rows, status, trials, summary, conf = [], {p: [] for p in pool["Person"]}, [], [], np.zeros((K, K), int)
    for (name, what, _), d in zip(runs, loaded):
        params = fit(rule, d["v"], d["vy"], None)
        pred_file = apply(rule, params, d["t"])
        S = stored_scores(rule, params, d["t"])
        if rule != "ordinal":
            assert (S.argmax(1) == pred_file).all(), "stored scores do not give the answer"
        y, pred = di[d["ty"]], di[pred_file]                      # display indices
        P = np.zeros_like(S)
        P[:, di] = S
        confid = P[np.arange(len(pred)), pred]                   # the score of the predicted category
        val, test = set(d["vp"]), dict(zip(d["tp"], pred == y))
        assert set(d["vp"]) | set(d["tp"]) <= set(pool["Person"]) and not set(d["vp"]) & set(d["tp"])
        for p in pool["Person"]:
            status[p].append("validation" if p in val else (("test: right" if test[p] else "test: wrong") if p in test else "training"))
        n_fit = len(pool) - len(val) - len(test)
        for c in range(K):
            in_c = pool[pool["Stage"].map(label_of) == c]["Person"]
            te_c = [p for p in in_c if p in test]
            right = sum(test[p] for p in te_c)
            split_rows.append({"Trial": name, "Trial differs by": what, "Category": Q["names"][c], "People used": len(in_c),
                               "Training people": len(in_c) - len(te_c) - sum(p in val for p in in_c),
                               "Validation people": sum(p in val for p in in_c), "Test people": len(te_c),
                               "Test predicted correctly": right, "Test predicted incorrectly": len(te_c) - right,
                               "Share of test predicted correctly": right / len(te_c) if te_c else None})
        rows = pd.DataFrame({"Person": d["tp"]})
        rows["Stage"] = rows["Person"].map(stage_of)
        rows["_y"], rows["_pred"] = y, pred
        for c in range(K):
            rows[f"Score {Q['names'][c]}"] = P[:, c]
        if rule == "ordinal":
            rows["Expected stage (0-3)"] = expected_stage(d["t"])
        rows = rows.assign(_o=rows["_y"] * 10 ** 6 + rows["Person"].map(number_of)).sort_values("_o")
        tab = pd.DataFrame({"#": range(1, len(rows) + 1), "Actual": [Q["names"][i] for i in rows["_y"]], "Actual #": rows["_y"] + 1,
                            "Stage": rows["Stage"].map(CDR).to_numpy(), "Person": rows["Person"].map(number_of).to_numpy()})
        for c in rows.columns:
            if c.startswith("Score ") or c.startswith("Expected"):
                tab[c] = rows[c].to_numpy()
        tab["Predicted"] = [Q["names"][i] for i in rows["_pred"]]
        tab["Predicted #"] = rows["_pred"].to_numpy() + 1
        right = rows["_y"].to_numpy() == rows["_pred"].to_numpy()
        tab["Correct"] = np.where(right, "yes", "no")
        tab["Correct #"] = right.astype(int)                                  # 1 = yes, 0 = no
        tab["Confidence"] = confid[rows.index.to_numpy()]
        trials.append((name, tab))
        for a, b in zip(y, pred):
            conf[a, b] += 1
        rec = [float((pred[y == c] == c).mean()) for c in range(K)]
        prec = [float((y[pred == c] == c).mean()) if (pred == c).any() else 0.0 for c in range(K)]
        f1 = [2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0 for p_, r_ in zip(prec, rec)]
        row = {"Trial": name, "Trial differs by": what, "Chosen epoch": d["epoch"], "Training people": n_fit,
               "Validation people": len(val), "Test people": len(test), "Accuracy": float((pred == y).mean()),
               "Balanced accuracy": float(np.mean(rec))}
        row.update({f"Recall {n}": r_ for n, r_ in zip(Q["names"], rec)})
        row["Macro F1"] = float(np.mean(f1))
        if K == 2:
            row["AUC"] = float(auc(y, softmax(d["t"])[:, 1]))
        else:
            wrong = pred != y
            row["Errors off by one stage"] = float((np.abs(pred - y)[wrong] == 1).mean()) if wrong.any() else None
        row["Errors with over 90% confidence"] = float(((confid > 0.9) & (pred != y)).mean())
        if rule == "shift" and K == 2:
            row["Cut-off on P(dementia), set on validation people"] = params[1]
        if rule == "ordinal":
            row["Stage cut points, set on validation people"] = ", ".join(f"{c:.3f}" for c in params[1])
        summary.append(row)

    sm = pd.DataFrame(summary)
    num = sm.select_dtypes("number").columns
    sm = pd.concat([sm, pd.DataFrame([{"Trial": "Mean", **sm[num].mean().to_dict()},
                                      {"Trial": "SD", **sm[num].std(ddof=1).to_dict()}])], ignore_index=True)
    ppl = pool.assign(Category=[Q["names"][label_of(s)] for s in pool["Stage"]], Stage=pool["Stage"].map(CDR),
                      Person=pool["Person"].map(number_of))[["Category", "Stage", "Person"]].reset_index(drop=True)
    for i, (name, what, _) in enumerate(runs):
        ppl[f"{name} ({what})"] = [status[p][i] for p in pool["Person"]]

    wb = Workbook()
    wb.remove(wb.active)
    add_df(wb, "Split counts", pd.DataFrame(split_rows), {3: 24})
    add_df(wb, "People (train or test)", ppl, {1: 22})
    for name, tab in trials:
        add_df(wb, name, tab, {2: 22, len(tab.columns) - 3: 22})
    add_df(wb, "Summary", sm, {1: 10})
    ep_rows, curves = [], []
    for (name, what, folder), d in zip(runs, loaded):
        loss, avg = val_curve(folder)
        if np.isfinite(avg).any() and int(np.nanargmin(avg)) + 1 != d["epoch"]:
            print(f"  note: {sample} {kind} {q} {name}: lowest 5-epoch average is epoch {int(np.nanargmin(avg)) + 1}, "
                  f"the run chose epoch {d['epoch']}")
        curves.append((what, loss, avg, d["epoch"]))
        for e in range(len(loss)):
            ep_rows.append({"Trial": name, "Trial differs by": what, "Epoch": e + 1, "Validation loss": loss[e],
                            "Validation loss, 5-epoch average": avg[e] if np.isfinite(avg[e]) else None,
                            "Chosen": "yes" if e + 1 == d["epoch"] else ""})
    add_df(wb, "Epochs", pd.DataFrame(ep_rows), {2: 16})
    ws = wb.create_sheet("Graphs")
    figs = []
    base = sm.iloc[:-2]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(base["Trial differs by"], base["Balanced accuracy"] * 100, color="#4C78A8")
    ax.axhline(Q["chance"] * 100, color="grey", ls="--", label=f"guessing ({Q['chance']:.0%})")
    ax.axhline(base["Balanced accuracy"].mean() * 100, color="#E45756", label="mean")
    ax.set_ylabel("Balanced accuracy (%)"); ax.set_ylim(0, 100); ax.legend()
    ax.set_title(f"{sample}, {kind}: {Q['title']}")
    figs.append(graph_png(fig))
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / K
    for c in range(K):
        ax.bar(np.arange(len(base)) + c * w, base[f"Recall {Q['names'][c]}"] * 100, w, label=Q["names"][c])
    ax.set_xticks(np.arange(len(base)) + 0.4 - w / 2, base["Trial differs by"])
    ax.set_ylabel("Test people predicted correctly (%)"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
    ax.set_title("Share predicted correctly, per category")
    figs.append(graph_png(fig))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(conf, cmap="Blues")
    for a in range(K):
        for b in range(K):
            ax.text(b, a, conf[a, b], ha="center", va="center", color="white" if conf[a, b] > conf.max() / 2 else "black")
    short = [n.split(" (")[0] for n in Q["names"]]
    ax.set_xticks(range(K), short, rotation=30); ax.set_yticks(range(K), short)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("All 7 trials added up")
    figs.append(graph_png(fig))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (what, loss, avg, chosen) in enumerate(curves):
        colr = plt.cm.viridis(i / max(len(curves) - 1, 1))
        ep = np.arange(1, len(loss) + 1)
        ax.plot(ep, loss, color=colr, alpha=0.3, lw=1)
        ax.plot(ep, avg, color=colr, lw=1.8, label=f"{what}: epoch {chosen}")
        ax.plot(chosen, avg[chosen - 1] if np.isfinite(avg[chosen - 1]) else loss[chosen - 1], "o", color=colr, ms=7,
                markeredgecolor="black")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation loss")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("Validation loss per epoch (faint) and its 5-epoch average; dot = chosen epoch")
    ax.legend(fontsize=7, ncol=2)
    figs.append(graph_png(fig))
    row = 1
    for buf in figs:
        ws.add_image(XLImage(buf), f"A{row}")
        row += 30
    os.makedirs(OUT[sample], exist_ok=True)
    path = os.path.join(OUT[sample], f"{sample}_{kind}_{Q['tag']}.xlsx")
    wb.save(path)
    return dict(path=path, rule=rule, honest=hv, summary=sm, kind=kind, q=q, sample=sample,
                test_people=int(sm.iloc[0]["Test people"]), train_people=int(sm.iloc[0]["Training people"]),
                val_people=int(sm.iloc[0]["Validation people"]))


# ------------------------------------------------------------------ the summary workbook
def summary_book(done):
    rows = []
    for b in done:
        Q = QUESTIONS[b["q"]]
        sm = b["summary"]
        t = sm.iloc[:-2]
        r = {"Sample": b["sample"], "Network input": "whole brain (3D)" if b["kind"] == "3D" else "one slice (2D)",
             "Question": Q["title"], "Trials differ by": "random seed" if b["kind"] == "3D" else "slice height",
             "Trials": len(t), "Training people per trial": b["train_people"], "Validation people per trial": b["val_people"],
             "Test people per trial": b["test_people"], "Guessing": Q["chance"],
             "Balanced accuracy, mean": t["Balanced accuracy"].mean(), "Balanced accuracy, SD": t["Balanced accuracy"].std(ddof=1),
             "Accuracy, mean": t["Accuracy"].mean(), "AUC, mean": t["AUC"].mean() if "AUC" in t else None}
        for n in Q["names"]:
            r[f"Recall {n.split(' (')[0]}, mean"] = t[f"Recall {n}"].mean()
        for _, x in t.iterrows():
            r[f"{x['Trial']} ({x['Trial differs by']})"] = x["Balanced accuracy"]
        r["Workbook"] = os.path.relpath(b["path"], RES)
        rows.append(r)
    allr = pd.DataFrame(rows)
    k = load_workbook(KAGGLE_BOOK, read_only=True)["Summary"]
    head, *vals = list(k.iter_rows(values_only=True))
    ks = pd.DataFrame(vals, columns=head)
    kt = ks[~ks["Trial"].isin(["Mean", "SD"])]
    kag = {"Sample": "Kaggle (200 OASIS-1 people)", "Network input": "one slice (2D), slice 29", "Question": QUESTIONS["Q4"]["title"],
           "Trials differ by": "random seed", "Trials": len(kt), "Test people per trial": int(kt["Test Images"].iloc[0]),
           "Guessing": 0.25, "Balanced accuracy, mean": kt["Balanced Accuracy"].astype(float).mean(),
           "Balanced accuracy, SD": kt["Balanced Accuracy"].astype(float).std(ddof=1), "Accuracy, mean": kt["Accuracy"].astype(float).mean(),
           "Workbook": "KAGGLE/NeuroScan_results_Kaggle.xlsx"}
    allr = pd.concat([allr, pd.DataFrame([kag])], ignore_index=True)

    wb = Workbook()
    wb.remove(wb.active)
    add_df(wb, "All results", allr, {3: 34, 2: 18})
    main_cols = ["Sample", "Network input", "Question", "Trials differ by", "Guessing", "Balanced accuracy, mean",
                 "Balanced accuracy, SD", "Accuracy, mean", "AUC, mean"]
    add_df(wb, "Main question", allr[main_cols], {3: 34, 2: 18})
    ds = allr[allr["Sample"].isin(["NACC", "OASIS-1"])].sort_values(["Network input", "Question", "Sample"])
    add_df(wb, "1 Dataset", ds[["Network input", "Question", "Sample", "Training people per trial", "Test people per trial",
                                "Balanced accuracy, mean", "Balanced accuracy, SD", "AUC, mean"]], {2: 34, 1: 18})
    dd = allr[allr["Sample"].isin(["NACC", "OASIS-1"])].sort_values(["Sample", "Question", "Network input"])
    add_df(wb, "2 2D vs 3D", dd[["Sample", "Question", "Network input", "Trials differ by", "Balanced accuracy, mean",
                                "Balanced accuracy, SD", "AUC, mean"]], {2: 34, 3: 18})
    area = pd.read_csv(SLICE_AREA).set_index("z")["Brain_voxels_mean"] if os.path.exists(SLICE_AREA) else {}
    hr = []
    for b in done:
        if b["kind"] != "slices":
            continue
        for _, x in b["summary"].iloc[:-2].iterrows():
            z = int(x["Trial differs by"].split()[1])
            hr.append({"Sample": b["sample"], "Question": QUESTIONS[b["q"]]["title"], "Slice height": f"z {z}",
                       "Brain area on the average brain (voxels)": area.get(z) if len(area) else None,
                       "Balanced accuracy": x["Balanced accuracy"], "Accuracy": x["Accuracy"], "AUC": x.get("AUC")})
    if hr:
        add_df(wb, "3 Slice height", pd.DataFrame(hr), {2: 34, 4: 22})
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    wb.save(SUMMARY)


def main():
    everyone = {s: people(s) for s in OUT}
    done, missing = [], []
    for sample, kind, q, runs in SPECS:
        gone = [f for _, _, f in runs if not (os.path.exists(os.path.join(f, "result.json")))]
        if gone:
            missing.append(f"{sample} {kind} {q}: {len(gone)} of {len(runs)} runs not there yet")
            continue
        b = build(sample, kind, q, runs, everyone[sample])
        t = b["summary"].iloc[:-2]
        print(f"{os.path.relpath(b['path'], PROJECT)}: reading '{b['rule']}' (honest validation "
              + ", ".join(f"{r} {v:.1%}" for r, v in b["honest"].items()) + f"); test balanced accuracy "
              f"{t['Balanced accuracy'].mean():.1%} +- {t['Balanced accuracy'].std(ddof=1):.1%}")
        done.append(b)
    summary_book(done)
    print(f"{os.path.relpath(SUMMARY, PROJECT)}: {len(done)} workbooks + Kaggle")
    for m in missing:
        print("not built yet:", m)


if __name__ == "__main__":
    main()
