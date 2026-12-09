"""
NACC headline set again, with healthy vs dementia = CDR 0 vs CDR 0.5 or more (added 2026-11-25)
=================================================================================================
The rule since 2026-11-25: CDR 0.5 (very mild) counts as dementia, so nobody is left out (before: CDR 0 vs CDR 1+, with the
CDR 0.5 people left out). The old results stay where they are; this writes new folders.
Re-run here, unchanged except for that rule: the models behind the NACC healthy-vs-dementia headline
  3d_lr1e-4   whole-brain 3D network, Adam 1e-4 (the steady arm)
  2d_z69      slice z 69, the project's ResNet-18
  2d_z99      slice z 99 (= slice 29), the project's ResNet-18
for the 7 trials (seeds 42-294) and the 5 new-centre groups, with combo_test.py's own code (imported, as improve_test.py does;
only its question Q2 is redefined): the same people, the same split rule, the same 20% validation people, the same recipe
(up to 10 / 20 epochs, the epoch with the lowest 5-epoch-average validation loss), CPU with the same thread count. Because
nobody is left out now, each trial's training, validation and test people are exactly those of the 4-stage runs. Against the
old CDR 1+ runs: the same test people plus the CDR 0.5 ones, and the same training pool plus the CDR 0.5 ones; but the people
held back for validation in the mild and moderate stages differ, because validation_people() draws stage by stage from one
random sequence and the old runs had no CDR 0.5 stage in it.
Calibration ("shift"): the cut-off on P(dementia) with the best balanced accuracy on the validation people (ties: nearest 0.5),
used on the test people (code/NACC/combo_findings.py's rule; improve_findings.py's shift for healthy vs dementia is the same).
Findings (--findings): balanced accuracy (highest wins, and after the shift) and AUC, mean ± SD; how many trials / groups the
3D model beat each slice; group sizes; next to the same numbers recomputed from the old CDR 1+ runs (old trials:
SAMPLE/NACC/runs/combo_test/trial_<t>/Q2/{3d_lr1e-4, 2d_z69_val, 2d_z99_val}; old new centres:
.../private/improve_test/new_centres_<k>/Q2/<arm>/scores.npz). Check: the old numbers must come out as published (3D + shift
85.8% ± 2.4 over the trials, 84.8% ± 3.9 over the new-centre groups). Prints and saves aggregates only, never a person row or ID.
Output: SAMPLE/NACC/runs/headline_cdr05/ (per-person answers, git-ignored), log SAMPLE/NACC/runs/logs/headline_cdr05.log,
aggregates SAMPLE/NACC/runs/aggregates/headline_cdr05/ (by_run.csv, findings.txt).
USAGE: .venv/bin/python code/NACC/headline_cdr05.py [--smoke]          the runs (resumable: finished runs are skipped)
       .venv/bin/python code/NACC/headline_cdr05.py --findings         the numbers (works on a partly finished run)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--findings", action="store_true")
ARGS = ap.parse_args()
sys.argv = [sys.argv[0]]                  # combo_test.py reads its own (empty) arguments when imported
import combo_test as C                    # noqa: E402  (also re-checks that seed 42 gives the by-cut split)
import nacc_paths as P                    # noqa: E402

C.ARGS.smoke = ARGS.smoke                 # smoke: C.groups() keeps a few people per stage
if ARGS.smoke:
    C.MAX_EPOCHS = {"2d": 5, "3d": 5}
OUT = os.path.join(P.SMOKE, "headline_cdr05") if ARGS.smoke else os.path.join(P.THREE_D_PRIVATE, "headline_cdr05")
AGG = os.path.join(P.SMOKE, "headline_cdr05_aggregates") if ARGS.smoke else os.path.join(P.THREE_D, "headline_cdr05")
OLD_TRIALS = os.path.join(P.THREE_D_PRIVATE, "combo_test")
OLD_CENTRES = os.path.join(P.THREE_D_PRIVATE, "improve_test")
os.makedirs(OUT, exist_ok=True)
C.OUT = OUT
C.LOG = open(os.path.join(OUT if ARGS.smoke else P.LOGS, "headline_cdr05.log"), "a")
C.T0 = time.time()
OLD_Q2 = dict(C.Q["Q2"])
C.Q["Q2"].update(name="healthy vs dementia (CDR 0 vs CDR >= 0.5)", keep=lambda c: True)   # the only change

ARMS = ["3d_lr1e-4", "2d_z69", "2d_z99"]
TRIALS = range(1, 3) if ARGS.smoke else range(1, 8)
FOLDS = range(1, 2) if ARGS.smoke else range(1, C.N_FOLDS + 1)
RUNS = [f"trial_{t}" for t in TRIALS] + [f"new_centres_{k}" for k in FOLDS]
NAMES = {"3d_lr1e-4": "3D (Adam 1e-4)", "2d_z69": "slice z 69", "2d_z99": "slice z 99"}


# ------------------------------------------------------------------ scores
def new_folder(run, arm):
    return os.path.join(OUT, run.replace("new_centres_", "new_centres/fold_"), "Q2", arm)


def load_csv(d):
    def one(f):
        t = pd.read_csv(os.path.join(d, f))
        return (t["True_class"] == "Dementia").astype(int).to_numpy(), t["Dementia"].to_numpy()
    return (*one("val_predictions.csv"), *one("test_predictions.csv"))


def load_npz(d):
    z = np.load(os.path.join(d, "scores.npz"))
    k = int(z["chosen"]) - 1                                           # 'chosen' is the epoch number (1 = first)
    assert int(z["chosen"]) == json.load(open(os.path.join(d, "result.json")))["Chosen_epoch"]

    def p(lg):
        e = np.exp(lg - lg.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, 1]
    return z["val_y"].astype(int), p(z["val_logits"][k]), z["test_y"].astype(int), p(z["test_logits"][k])


def old_source(run, arm):
    if run.startswith("trial_"):
        return load_csv(os.path.join(OLD_TRIALS, run, "Q2", arm if arm.startswith("3d") else arm + "_val"))
    return load_npz(os.path.join(OLD_CENTRES, run, "Q2", arm))


def recall(y, pred):
    return [float((pred[y == c] == c).mean()) for c in (0, 1)]


def scores(yv, pv, yt, pt):
    """Highest wins (= cut-off 0.5), the shift (cut-off chosen on the validation people), AUC."""
    s = np.unique(pv)
    cuts = np.concatenate([[0.0], (s[:-1] + s[1:]) / 2, [1.0]])
    vb = np.array([np.mean(recall(yv, (pv >= c).astype(int))) for c in cuts])
    best = cuts[vb == vb.max()]
    cut = best[np.argmin(np.abs(best - 0.5))]
    r0, r1 = recall(yt, (pt > 0.5).astype(int)), recall(yt, (pt >= cut).astype(int))
    return {"Highest": np.mean(r0), "Shift": np.mean(r1), "AUC": float(C.auc(yt, pt)), "Cut": float(cut),
            "Dementia_found_shift": r1[1], "Healthy_right_shift": r1[0],
            "Test_healthy": int((yt == 0).sum()), "Test_dementia": int((yt == 1).sum()),
            "Val_healthy": int((yv == 0).sum()), "Val_dementia": int((yv == 1).sum())}


def findings():
    rows = []
    for run in RUNS:
        for arm in ARMS:
            d = new_folder(run, arm)
            if os.path.exists(os.path.join(d, "result.json")):
                j = json.load(open(os.path.join(d, "result.json")))
                rows.append({"Rule": "CDR 0 vs 0.5+", "Run": run, "Arm": arm, "Fit_people": j["Fit_people"],
                             **scores(*load_csv(d))})
            try:
                old = old_source(run, arm)
            except FileNotFoundError:
                continue
            rows.append({"Rule": "CDR 0 vs 1+ (old)", "Run": run, "Arm": arm, **scores(*old)})
    df = pd.DataFrame(rows)
    os.makedirs(AGG, exist_ok=True)
    df.to_csv(os.path.join(AGG, "by_run.csv"), index=False)
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    for rule in ("CDR 0 vs 1+ (old)", "CDR 0 vs 0.5+"):
        for kind, label in (("trial_", "7 trials"), ("new_centres_", "5 new-centre groups")):
            w = df[(df["Rule"] == rule) & df["Run"].str.startswith(kind)]
            if w.empty:
                continue
            n = w.groupby("Arm").size()
            say(f"\n## {rule}, {label} (runs found: " + ", ".join(f"{NAMES[a]} {n.get(a, 0)}" for a in ARMS) + ")")
            g = w[w["Arm"] == "2d_z69"]
            say("group sizes per run (mean): " + (f"{g['Fit_people'].mean():,.0f} training, " if "Fit_people" in g and g['Fit_people'].notna().any() else "")
                + f"{(g['Val_healthy'] + g['Val_dementia']).mean():,.0f} validation ({g['Val_dementia'].mean():,.0f} dementia), "
                f"{(g['Test_healthy'] + g['Test_dementia']).mean():,.0f} test ({g['Test_healthy'].mean():,.0f} healthy, "
                f"{g['Test_dementia'].mean():,.0f} dementia)")
            for arm in ARMS:
                a = w[w["Arm"] == arm]
                say(f"  {NAMES[arm]:15s} highest wins {a['Highest'].mean():.1%} ± {a['Highest'].std():.1%}; "
                    f"after the shift {a['Shift'].mean():.1%} ± {a['Shift'].std():.1%} (dementia found "
                    f"{a['Dementia_found_shift'].mean():.0%}, healthy right {a['Healthy_right_shift'].mean():.0%}); "
                    f"AUC {a['AUC'].mean():.3f} ± {a['AUC'].std():.3f}")
            three = w[w["Arm"] == "3d_lr1e-4"].set_index("Run")
            for sl in ("2d_z69", "2d_z99"):
                b = w[w["Arm"] == sl].set_index("Run")
                common = three.index.intersection(b.index)
                if common.empty:
                    continue
                parts = []
                for col, lab in (("Highest", "highest wins vs highest wins"), ("Shift", "shift vs shift"),
                                 ("AUC", "AUC vs AUC")):
                    dlt = three.loc[common, col] - b.loc[common, col]
                    parts.append(f"{lab} {(dlt > 1e-12).sum()} of {len(common)}")
                dlt = three.loc[common, "Shift"] - b.loc[common, "Highest"]
                parts.append(f"3D shift vs slice highest wins {(dlt > 1e-12).sum()} of {len(common)}")
                say(f"  3D beat {NAMES[sl]}: " + "; ".join(parts))
    open(os.path.join(AGG, "findings.txt"), "w").write("\n".join(out) + "\n")
    o = df[(df["Rule"] == "CDR 0 vs 1+ (old)") & (df["Arm"] == "3d_lr1e-4")]
    for kind, want in (("trial_", 0.858), ("new_centres_", 0.848)):
        x = o[o["Run"].str.startswith(kind)]["Shift"]
        if len(x) == (7 if kind == "trial_" else 5):
            print(f"CHECK old 3D + shift, {kind[:-1]}: {x.mean():.1%} (published {want:.1%}) -> "
                  f"{'PASS' if abs(x.mean() - want) < 0.0005 else 'FAIL'}")


def check_people():
    """Each new run has exactly the people of the 4-stage split; the old healthy-vs-dementia test people are all in it."""
    for run in RUNS:
        fit, val, te, _ = C.groups("Q2", run)
        q4 = C.groups("Q4", run)
        assert all(set(a["Person"]) == set(b["Person"]) for a, b in zip((fit, val, te), q4[:3])), run
        C.Q["Q2"], new = dict(OLD_Q2), C.Q["Q2"]
        ofit, oval, ote, _ = C.groups("Q2", run)
        C.Q["Q2"] = new
        assert set(ote["Person"]) <= set(te["Person"])
        if not ARGS.smoke:   # (the smoke test keeps only a few people per stage, so only the test check applies there)
            assert set(ofit["Person"]) | set(oval["Person"]) <= set(fit["Person"]) | set(val["Person"])
        assert (set(te["Person"]) - set(ote["Person"])) == set(te.loc[te["Category"] == "VeryMildDemented", "Person"])
    C.log(f"CHECK people: in all {len(RUNS)} runs the new groups are the 4-stage groups; test people = the old CDR 1+ test people "
          f"plus the CDR 0.5 ones; old training + validation people all in the new training + validation -> PASS")


def main():
    if ARGS.findings:
        findings()
        return
    import torch
    C.log(f"headline set, CDR 0 vs CDR 0.5+: CPU {torch.get_num_threads()} threads; output {OUT}")
    check_people()
    for run in RUNS:
        for arm in ARMS:
            C.do(run, "Q2", arm)
    C.log("Done")
    findings()


if __name__ == "__main__":
    main()
