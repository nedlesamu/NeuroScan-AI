"""
Improvement test on NACC: what raises the score for real (added 2026-11-20)
==========================================================================
Side test. Nothing in the project's own network, results or workbook changes. The same 6,038 SCAN people, the same 7 trials
(seeds 42-294), the same training / validation / test people and the same training recipes as the combo test
(code/NACC/combo_test.py, whose functions are reused unchanged). New: every run saves the raw scores (logits) of the
validation and test people after EVERY epoch, so ways of reading the scores (a shift chosen on the validation people,
averaging epochs, averaging models) can be tried afterwards without training again (code/NACC/improve_findings.py).
Runs, in this order (resumable: finished runs are skipped):
  A  Q4 slices z 69 and z 99 again (must reproduce the combo test's saved test answers exactly)
  B  2.5D: slices z 59, z 69 and z 79 as the 3 colour channels of one picture (otherwise the project's network), Q2 and Q4
  C  slice z 69 with 2 more random starts (seed + 1000 and + 2000; same people), Q2 and Q4
  D  steadier 3D (Adam 1e-4) for Q4
  F  new centres (Q2): steadier 3D and slices z 69 / z 99, each centre group tested by models trained on the other centres,
     to check that the shift chosen on the validation people also works on centres never seen (slices must reproduce the
     combo test's new-centres answers exactly)
  E  Q2 slices and steadier 3D again (must reproduce the saved steady-phase answers exactly), for epoch averaging
CPU with the combo test's thread count (results are exactly repeatable). One heavy job at a time.
Output: SAMPLE/NACC/runs/improve_test/trial_<t>/<Q>/<arm>/ (scores.npz, result.json; git-ignored, lists people),
log SAMPLE/NACC/runs/logs/improve_test.log, SAMPLE/NACC/runs/improve_test/status.json (read by code/NACC/improve_progress.py).
USAGE: .venv/bin/python code/NACC/improve_test.py [--smoke] [--only <run>/<Q>/<arm> ...]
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
ap.add_argument("--only", nargs="*", default=None)
ARGS = ap.parse_args()
sys.argv = [sys.argv[0]]                  # combo_test.py reads its own (empty) arguments when imported
import combo_test as C                    # noqa: E402  (also re-checks that seed 42 gives the by-cut split)
import nacc_paths as P                   # noqa: E402
import torch                              # noqa: E402
import torch.nn as nn                     # noqa: E402
from PIL import Image                     # noqa: E402
from torch.utils.data import DataLoader   # noqa: E402
from torchvision import transforms        # noqa: E402

C.ARGS.smoke = ARGS.smoke                 # smoke: C.groups() keeps a few people per stage
OUT = os.path.join(P.SMOKE, "improve_test") if ARGS.smoke else os.path.join(P.THREE_D_PRIVATE, "improve_test")
os.makedirs(OUT, exist_ok=True)
C.LOG = open(os.path.join(OUT if ARGS.smoke else P.LOGS, "improve_test.log"), "a")
C.T0 = time.time()
MAX_EPOCHS = {"2d": 5 if ARGS.smoke else 10, "3d": 5 if ARGS.smoke else 20}
OLD = os.path.join(P.THREE_D_PRIVATE, "combo_test")
STATUS = os.path.join(OUT, "status.json")

T = range(1, 3) if ARGS.smoke else range(1, 8)
PLAN = ([(f"trial_{t}", "Q4", a) for t in T for a in ("2d_z69", "2d_z99")]                                    # A
        + [(f"trial_{t}", q, "25d_z59-69-79") for q in ("Q2", "Q4") for t in T]                                 # B
        + [(f"trial_{t}", q, f"2d_z69_s{s}") for q in ("Q2", "Q4") for s in (1000, 2000) for t in T]            # C
        + [(f"trial_{t}", "Q4", "3d_lr1e-4") for t in T]                                                       # D
        + [(f"new_centres_{k}", "Q2", a) for k in (range(1, 2) if ARGS.smoke else range(1, 6))
           for a in ("3d_lr1e-4", "2d_z69", "2d_z99")]                                                          # F
        + [(f"trial_{t}", "Q2", a) for t in T for a in ("2d_z69", "2d_z99")]                                    # E
        + [(f"trial_{t}", "Q2", "3d_lr1e-4") for t in T])
if ARGS.only:
    PLAN = [p for p in PLAN if "/".join(p) in ARGS.only]


def folder(job):
    return os.path.join(OUT, *job)


def reference(run, q, arm):
    """The combo test's saved run that this run must reproduce exactly, if there is one."""
    if run.startswith("new_centres"):
        return os.path.join(OLD, "new_centres", "fold_" + run.split("_")[-1], q, arm)
    if arm in ("2d_z69", "2d_z99"):
        return os.path.join(OLD, run, q, arm if q == "Q4" else arm + "_val")
    if q == "Q2" and arm == "3d_lr1e-4":
        return os.path.join(OLD, run, q, arm)
    return None


def status(current=None):
    jobs = []
    for job in PLAN:
        f = os.path.join(folder(job), "result.json")
        jobs.append({"job": "/".join(job), "done": os.path.exists(f),
                     "minutes": json.load(open(f)).get("Minutes") if os.path.exists(f) else None})
    tmp = STATUS + ".tmp"
    json.dump({"updated": time.time(), "pid": os.getpid(), "jobs": jobs, "current": current}, open(tmp, "w"))
    os.replace(tmp, STATUS)


def inputs(arm, rows):
    if arm.startswith("25d"):
        zs = [int(z) for z in arm.split("_z")[1].split("-")]
        resize = transforms.Resize((C.IMAGE_SIZE, C.IMAGE_SIZE))

        def pic(z, r):
            return resize(Image.open(os.path.join(P.PICTURES_BY_STAGE, f"z{z}", r.Category, r.File)).convert("L"))
        return [Image.merge("RGB", [pic(z, r) for z in zs]) for r in rows.itertuples()], C.step2.TRANSFORM
    return C.inputs(arm.split("_s")[0] if arm.startswith("2d") else "3d", rows)


def train(job):
    """C.arm_net's recipe, step for step (so a re-run gives the same model), but keeping every epoch's raw scores."""
    run, q, arm = job
    fit, val, te, seed = C.groups(q, run)
    off = int(arm.split("_s")[1]) if "_s" in arm else 0
    K, is3d = C.Q[q]["K"], arm.startswith("3d")
    torch.manual_seed(seed + off)
    model = C.Net3D(K) if is3d else C.Net2D(K)
    data = {}
    for nm, g in (("fit", fit), ("val", val), ("test", te)):
        xs, t = inputs(arm, g)
        data[nm] = (xs, torch.tensor(g["y"].to_numpy()))
    yf = fit["y"].to_numpy()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(yf) / (K * np.maximum(np.bincount(yf, minlength=K), 1)),
                                                        dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4 if is3d else C.LEARNING_RATE)   # the 3D arm here is lr 1e-4
    loader = DataLoader(C.Items(data["fit"][0], data["fit"][1], t), batch_size=8 if is3d else C.BATCH_SIZE, shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(seed + off))
    ebs = 16 if is3d else 128
    max_ep = MAX_EPOCHS["3d" if is3d else "2d"]
    vl, tl, losses, t0, times = [], [], [], time.time(), []
    model.train()
    for epoch in range(1, max_ep + 1):
        status({"job": "/".join(job), "epoch": epoch - 1, "max_epochs": max_ep, "started": t0, "epoch_times": times})
        total, n = 0.0, 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total, n = total + loss.item() * len(y), n + len(y)
        vo = C.outputs(model, data["val"][0], t, ebs)
        vloss = criterion(vo, data["val"][1]).item()
        to = C.outputs(model, data["test"][0], t, ebs)
        vl.append(vo.numpy()), tl.append(to.numpy()), losses.append(vloss), times.append(time.time())
        vbal = C.bal(data["val"][1].numpy(), vo.numpy(), K)
        C.log(f"    epoch {epoch:2d}: train loss {total / n:.3f}, validation loss {vloss:.3f}, validation balanced {vbal:.1%}")
    sm = np.full(len(losses), np.nan)
    sm[2:-2] = np.convolve(losses, np.ones(5) / 5, mode="valid")
    chosen = int(np.nanargmin(sm)) + 1
    return fit, val, te, seed + off, np.stack(vl), np.stack(tl), np.array(losses), chosen


def do(job):
    d = folder(job)
    if os.path.exists(os.path.join(d, "result.json")):
        C.log(f"{'/'.join(job)}: already done, skipped")
        return
    run, q, arm = job
    C.log(f"{run} / {q} ({C.Q[q]['name']}) / {arm}")
    t0 = time.time()
    fit, val, te, seed, vl, tl, losses, chosen = train(job)
    K = C.Q[q]["K"]
    tp = torch.softmax(torch.from_numpy(tl[chosen - 1]), 1).numpy()
    y = te["y"].to_numpy()
    res = {"Run": run, "Question": q, "Arm": arm, "Seed": seed, "Fit_people": len(fit), "Validation_people": len(val),
           "Test_people": len(te), "Minutes": round((time.time() - t0) / 60, 1), "Chosen_epoch": chosen,
           "Balanced_Accuracy": C.bal(y, tp, K)}
    if K == 2:
        res["AUC"] = float(C.auc(y, tp[:, 1]))
    ref = reference(run, q, arm)
    if ref and os.path.exists(os.path.join(ref, "test_predictions.csv")):
        cols = [C.Q[q]["classes"][k] for k in range(K)]
        diffs = []
        for nm, logits, g in (("test", tl, te), ("val", vl, val)):
            f = os.path.join(ref, f"{nm}_predictions.csv")
            if os.path.exists(f):
                old = pd.read_csv(f)
                p = torch.softmax(torch.from_numpy(logits[chosen - 1]), 1).numpy()
                same = old["Person"].astype(str).tolist() == g["Person"].astype(str).tolist()
                diffs.append(float(np.abs(p - old[cols].to_numpy().astype(np.float32)).max()) if same else float("inf"))  # CSV text is float32
        res["Check_largest_difference"] = max(diffs)
        C.log(f"  CHECK {'/'.join(job)} against the combo test's saved answers: largest difference {max(diffs):.2e} -> "
              f"{'PASS' if max(diffs) == 0 else 'FAIL'}")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "scores.npz"), val_logits=vl, test_logits=tl, val_loss=losses, chosen=chosen,
                        val_y=val["y"].to_numpy(), test_y=y, val_person=val["Person"].astype(str).to_numpy(dtype=str),
                        test_person=te["Person"].astype(str).to_numpy(dtype=str))
    json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
    line = f"  RESULT {'/'.join(job)}: balanced accuracy {res['Balanced_Accuracy']:.1%}"
    C.log(line + (f", AUC {res['AUC']:.3f}" if "AUC" in res else "") + f", epoch {chosen}, {res['Minutes']:.0f} min")


def main():
    C.log(f"improvement test: CPU {torch.get_num_threads()} threads; {len(PLAN)} runs planned; output {OUT}")
    for job in PLAN:
        do(job)
    status()
    C.log("Done")


if __name__ == "__main__":
    main()
