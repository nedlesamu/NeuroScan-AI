"""
Pooled training: NACC SCAN + older NACC + OASIS-1 in one sample (added 2026-12-10)
================================================================================
People: 10,019 (NACC SCAN 6,038, older NACC 3,746, OASIS-1 235), read from the packed arrays
  SAMPLE/NACC/work/pooled_cache/      nacc_people.csv, nacc_slices_7heights_uint8.npy, nacc_vol_2mm_uint8.npy
  SAMPLE/OASIS-1/vol3d/               all_people_ids.csv, all_people_slices_7heights_uint8.npy, all_people_vol_2mm_uint8.npy
People are numbered 0..10018 (NACC rows in file order, then OASIS-1 sessions); no NACC ID is written anywhere.
Splits: 7 trials, seeds 42, 84, ... 294. Within each group (stage x sample; groups under 10 people are joined into one
  group per stage) the people are shuffled with the trial's seed: 20% test, then 20% of the rest validation, the rest
  training (64 / 16 / 20). The same 7 splits are used by every network input and both questions.
Questions: 2class = CDR 0 vs CDR 0.5+ (classes 1, 2); 4class = CDR 0 / 0.5 / 1 / 2+ (classes 1-4).
Inputs (8): 3d = whole brain at 2 mm (69 x 86 x 73), 3D network from scratch (5 blocks, 16-256 filters), batch 8,
  up to 20 epochs; z59 ... z119 = one slice at that height, ResNet-18 with ImageNet weights, 128 x 128, batch 32,
  up to 10 epochs. Both: Adam 1e-4, class-weighted loss, no augmentation, GPU.
Epoch: the one with the lowest 5-epoch average validation loss.
Output (numbers only, no IDs): SAMPLE/NACC/runs/pooled_v2/<task>/<input>/trial_<t>.npz with the validation and test
  people's numbers, true classes, samples and network outputs at the chosen epoch, and the loss of every epoch.
USAGE: .venv/bin/python code/pooled/train_pooled.py [--smoke] [--task 2class 4class] [--input 3d z59 ...] [--trial 1 ...]
       (resumable: finished runs are skipped)
"""
import argparse
from contextlib import nullcontext
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(PROJECT, "SAMPLE", "NACC", "work", "pooled_cache")
OASIS = os.path.join(PROJECT, "SAMPLE", "OASIS-1")
HEIGHTS = [59, 69, 79, 89, 99, 109, 119]
INPUTS = ["3d"] + [f"z{h}" for h in HEIGHTS]
TASKS = {"2class": 2, "4class": 4}
SEEDS = [42 * t for t in range(1, 8)]
STAGES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
SAMPLES = ["NACC SCAN (3T)", "NACC older (1.5T and 3T)", "OASIS-1 (1.5T)"]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="a quarter of the people, 5 epochs, separate output folder")
ap.add_argument("--task", nargs="*", default=list(TASKS))
ap.add_argument("--input", nargs="*", default=[i for i in INPUTS if i != "3d"] + ["3d"])
ap.add_argument("--trial", nargs="*", type=int, default=list(range(1, 8)))
ARGS = ap.parse_args()

OUT = os.path.join(PROJECT, "SAMPLE", "NACC", "runs", "pooled_v2" + ("_smoke" if ARGS.smoke else ""))
MAX_EPOCHS = {"3d": 5 if ARGS.smoke else 20, "2d": 5 if ARGS.smoke else 10}
USE_CUDA = torch.cuda.is_available()
DEV = torch.device("cuda" if USE_CUDA else "cpu")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(msg):
    s = f"[{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# ------------------------------------------------------------------ people
def load_people():
    n = pd.read_csv(os.path.join(CACHE, "nacc_people.csv"))
    nacc = pd.DataFrame({"stage": n["Category"].map(STAGES.index).to_numpy(),
                         "sample": np.where(n["SOURCE"] == "SCAN", 0, 1)})
    ids = pd.read_csv(os.path.join(OASIS, "vol3d", "all_people_ids.csv"))["Session_ID"]
    s = pd.read_csv(os.path.join(OASIS, "tables", "oasis1_sessions.csv")).set_index("session_id")
    cdr = s.loc[ids, "cdr"].to_numpy()
    oas = pd.DataFrame({"stage": np.select([cdr == 0, cdr == 0.5, cdr == 1, cdr >= 2], [0, 1, 2, 3], -1),
                        "sample": 2})
    p = pd.concat([nacc, oas], ignore_index=True)
    assert len(p) == 10019 and (p["stage"] >= 0).all(), "people do not add up to 10,019"
    assert p["stage"].value_counts().sort_index().tolist() == [5454, 3506, 797, 262], "stage counts changed"
    return p


PEOPLE = load_people()


def make_split(seed):
    """0 = training, 1 = validation, 2 = test, for every person."""
    st, sa = PEOPLE["stage"].to_numpy(), PEOPLE["sample"].to_numpy()
    cell = st * 10 + sa
    sizes = pd.Series(cell).value_counts()
    small = np.isin(cell, sizes[sizes < 10].index)
    cell = np.where(small, st * 10 + 9, cell)          # small groups joined per stage
    rng = np.random.RandomState(seed)
    role = np.zeros(len(PEOPLE), dtype=np.int8)
    for c in sorted(np.unique(cell)):
        idx = rng.permutation(np.where(cell == c)[0])
        n_test = int(round(0.2 * len(idx)))
        n_val = int(round(0.2 * (len(idx) - n_test)))
        role[idx[:n_test]] = 2
        role[idx[n_test:n_test + n_val]] = 1
    return role


def save_splits():
    path = os.path.join(OUT, "splits.npz")
    roles = np.stack([make_split(s) for s in SEEDS])
    if os.path.exists(path):
        old = np.load(path)
        assert (old["role"] == roles).all(), "the splits changed since the saved ones"
    else:
        np.savez_compressed(path, role=roles, stage=PEOPLE["stage"].to_numpy(np.int8),
                            sample=PEOPLE["sample"].to_numpy(np.int8), seeds=np.array(SEEDS))
    for t, r in enumerate(roles, 1):
        log(f"trial {t} (seed {SEEDS[t - 1]}): {(r == 0).sum():,} training, {(r == 1).sum():,} validation, "
            f"{(r == 2).sum():,} test people")
    return roles


# ------------------------------------------------------------------ inputs
_CACHE = {}


def inputs(kind):
    """All 10,019 people's input for one network input, ready for the GPU (2D) or in memory (3D)."""
    if kind in _CACHE:
        return _CACHE[kind]
    _CACHE.clear()
    if USE_CUDA:
        torch.cuda.empty_cache()
    if kind == "3d":
        a = np.load(os.path.join(CACHE, "nacc_vol_2mm_uint8.npy"), mmap_mode="r")
        b = np.load(os.path.join(OASIS, "vol3d", "all_people_vol_2mm_uint8.npy"), mmap_mode="r")
        x = torch.from_numpy(np.concatenate([a, b]))              # (10019, 69, 86, 73) uint8, CPU
    else:
        k = HEIGHTS.index(int(kind[1:]))
        a = np.load(os.path.join(CACHE, "nacc_slices_7heights_uint8.npy"), mmap_mode="r")[:, k]
        b = np.load(os.path.join(OASIS, "vol3d", "all_people_slices_7heights_uint8.npy"), mmap_mode="r")[:, k]
        raw = torch.from_numpy(np.concatenate([a, b]))            # (10019, 208, 176) uint8
        parts = []
        for i in range(0, len(raw), 512):                         # resized to 128 x 128 as the picture code did
            v = raw[i:i + 512].to(DEV).float().div(255).unsqueeze(1)
            out_s = F.interpolate(v, size=(128, 128), mode="bilinear", antialias=True, align_corners=False)
            parts.append(out_s.half() if USE_CUDA else out_s)
        x = torch.cat(parts)                                      # (10019, 1, 128, 128) float16, GPU
    assert len(x) == len(PEOPLE)
    _CACHE[kind] = x
    log(f"  inputs {kind}: {tuple(x.shape)}")
    return x


MEAN = torch.tensor(IMAGENET_MEAN, device=DEV).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, device=DEV).view(1, 3, 1, 1)


def batch(kind, x, idx):
    if kind == "3d":
        return x[torch.as_tensor(idx)].to(DEV, non_blocking=True).float().div(255).unsqueeze(1)
    v = x[torch.as_tensor(idx, device=DEV)].float().expand(-1, 3, -1, -1)
    return (v - MEAN) / STD


# ------------------------------------------------------------------ networks (as code/NACC/combo_test.py)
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


def outputs(model, kind, x, idx, bs):
    model.eval()
    out = []
    with torch.no_grad():                    # full 32-bit precision, so two scores are never rounded to the same value
        for i in range(0, len(idx), bs):
            out.append(model(batch(kind, x, idx[i:i + bs])).float())
    model.train()
    return torch.cat(out)


def labels(task):
    st = PEOPLE["stage"].to_numpy()
    return (st > 0).astype(np.int64) if task == "2class" else st.astype(np.int64)


# ------------------------------------------------------------------ one run
def run(task, kind, trial, roles):
    path = os.path.join(OUT, task, kind, f"trial_{trial}.npz")
    if os.path.exists(path):
        log(f"{task} / {kind} / trial {trial}: already done, skipped")
        return
    K, seed, is3d = TASKS[task], SEEDS[trial - 1], kind == "3d"
    role, y = roles[trial - 1], labels(task)
    fit, val, test = (np.where(role == r)[0] for r in (0, 1, 2))
    assert not (set(fit) & set(val)) and not (set(fit) & set(test)) and not (set(val) & set(test))
    if ARGS.smoke:
        fit, val, test = fit[::4], val[::4], test[::4]
    x = inputs(kind)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = (Net3D(K) if is3d else Net2D(K)).to(DEV)
    w = len(fit) / (K * np.maximum(np.bincount(y[fit], minlength=K), 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEV))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    bs, ebs = (8, 32) if is3d else (32, 256)
    yt = {k: torch.as_tensor(y[v], device=DEV) for k, v in (("val", val), ("test", test))}
    gen = np.random.RandomState(seed)
    log(f"{task} / {kind} / trial {trial} (seed {seed}): {len(fit):,} training, {len(val):,} validation, "
        f"{len(test):,} test people")
    t0 = time.time()
    train_loss, val_loss, val_out, test_out = [], [], [], []
    model.train()
    for epoch in range(1, MAX_EPOCHS["3d" if is3d else "2d"] + 1):
        order = gen.permutation(fit)
        total = 0.0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            target = torch.as_tensor(y[idx], device=DEV)
            optimizer.zero_grad(set_to_none=True)
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if USE_CUDA else nullcontext()
            with amp:
                out = model(batch(kind, x, idx))
            loss = criterion(out.float(), target)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        vo, to = outputs(model, kind, x, val, ebs), outputs(model, kind, x, test, ebs)
        vl = criterion(vo, yt["val"]).item()
        train_loss.append(total / len(fit))
        val_loss.append(vl)
        val_out.append(vo.cpu().numpy().astype(np.float64))
        test_out.append(to.cpu().numpy().astype(np.float64))
        vacc = float(np.mean([(vo.argmax(1)[yt["val"] == c] == c).float().mean().item()
                              for c in range(K) if (yt["val"] == c).any()]))
        log(f"    epoch {epoch:2d}: training loss {total / len(fit):.3f}, validation loss {vl:.3f}, "
            f"validation balanced accuracy {vacc:.1%}")
    vl = np.array(val_loss)
    avg = np.full(len(vl), np.nan)
    avg[2:-2] = np.convolve(vl, np.ones(5) / 5, mode="valid")
    chosen = int(np.nanargmin(avg)) + 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, val_idx=val, val_y=y[val], val_sample=PEOPLE["sample"].to_numpy()[val],
                        val_logits=val_out[chosen - 1], test_idx=test, test_y=y[test],
                        test_sample=PEOPLE["sample"].to_numpy()[test], test_logits=test_out[chosen - 1],
                        train_loss=np.array(train_loss), val_loss=vl, chosen=chosen, seed=seed,
                        n_fit=len(fit), n_val=len(val), n_test=len(test), K=K)
    os.replace(tmp, path)
    log(f"  done {task} / {kind} / trial {trial}: chosen epoch {chosen}, {(time.time() - t0) / 60:.1f} min")


def main():
    if USE_CUDA:
        torch.backends.cudnn.benchmark = True
    dev_name = torch.cuda.get_device_name(0) if USE_CUDA else f"CPU ({torch.get_num_threads()} threads)"
    log(f"pooled training on {dev_name}; output {OUT}; {len(PEOPLE):,} people")
    roles = save_splits()
    anat = pd.read_csv(os.path.join(OASIS, "vol3d", "all_people_slices_anatomy.csv"))
    anat.groupby("z")[["Brain_voxels", "Fluid_voxels", "Grey_voxels", "White_voxels"]].mean().to_csv(
        os.path.join(OUT, "slice_area_by_height.csv"))
    for kind in ARGS.input:
        for task in ARGS.task:
            for trial in ARGS.trial:
                run(task, kind, trial, roles)
    log("Done")


if __name__ == "__main__":
    main()
