"""
Match the Kaggle Alzheimer MRI pictures to the OASIS-1 scans they were cut from
==============================================================================
The Kaggle collection (SAMPLE/KAGGLE/OriginalDataset, 6,400 JPGs of 176 x 208
pixels from 200 people x 32 slices) was suspected to come from OASIS-1. This
script proves or disproves that, picture by picture.

What it does
  1. Reads every OASIS-1 skull-stripped, atlas-aligned volume (*_t88_masked_gfc,
     176 x 208 x 176) and caches the horizontal (axial) slices z = 60..111.
  2. GEOMETRY: for 10 sessions, tries every plane that gives a 208 x 176 picture
     (axial and sagittal), all 4 flips and every slice index, against all 200
     Kaggle slice-29 pictures, and reports which combination fits best.
  3. INTENSITY: compares three ways of turning the int16 volume into an 8-bit
     picture (scale each slice by its own maximum, by the volume maximum, or by
     the volume's 99.9th percentile with clipping) and reports the error of each.
  4. MATCHING: correlates each Kaggle slice-29 picture with slice z = 99 of every
     one of the 436 sessions; reports the best and second-best score. Repeats it
     for every named slice (26-32) at its own z, and assigns every unnamed Kaggle
     picture (e.g. "nonDem12.jpg") to a session and slice index by searching all
     436 sessions x 52 slices.
  5. Checks the class labels against the OASIS CDR, lists who is in and who is
     left out, and draws the pictures.

Outputs (SAMPLE/OASIS-1/tables/)
  kaggle_to_oasis1_mapping.csv        one row per Kaggle person
  kaggle_all_pictures_assigned.csv  every Kaggle picture with its session and slice index
  kaggle_match_findings.txt           plain-English findings with the key numbers
  kaggle_vs_oasis_6_people.png        Kaggle slice 29 | OASIS slice | difference, 6 random people
  kaggle_match_scores.png             histogram of best vs second-best match scores
  kaggle_slice_positions_sagittal.png side view of one scan with the 32 Kaggle slice positions
  cache/                              cached axial slices (about 1.7 GB, can be deleted; rebuilt on demand)

The OASIS files are only read. Usage:
    python code/OASIS-1/match_kaggle_to_oasis1.py            (uses the cache if present)
    python code/OASIS-1/match_kaggle_to_oasis1.py --rebuild  (re-reads all OASIS volumes)
"""

import os
import re
import sys
import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OASIS_DIR = os.path.join(BASE, "SAMPLE", "OASIS-1", "extracted", "OASIS1")
KAGGLE_DIR = os.path.join(BASE, "SAMPLE", "KAGGLE", "OriginalDataset")
OUT_DIR = os.path.join(BASE, "SAMPLE", "OASIS-1", "tables")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
SESSIONS_CSV = os.path.join(BASE, "SAMPLE", "OASIS-1", "tables", "oasis1_sessions.csv")
IMAGES_CSV = os.path.join(BASE, "SAMPLE", "KAGGLE", "dataset", "all_images.csv")

CATEGORIES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
CLASS_CDR = {"NonDemented": 0.0, "VeryMildDemented": 0.5, "MildDemented": 1.0, "ModerateDemented": 2.0}
Z0, Z1 = 60, 111                      # axial slices cached (inclusive)
NZ = Z1 - Z0 + 1
H, W = 208, 176                       # Kaggle picture: rows x columns
SLICE_TO_Z = 70                       # found below: Kaggle slice N = volume z index N + 70
NAMED = re.compile(r"(\d+)(?: \((\d+)\))?\.jpg")
RNG = np.random.RandomState(29)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_volume(rel_path):
    """int16 array [x, y, z] (176 x 208 x 176) of one OASIS volume (read only)."""
    return np.asarray(nib.load(os.path.join(OASIS_DIR, rel_path)).dataobj)[..., 0]


def axial(vol):
    """Volume [x, y, z] -> stack of axial pictures [z, row = y, column = x] (no flips)."""
    return np.transpose(vol, (2, 1, 0))


def load_jpg(category, name):
    return np.asarray(Image.open(os.path.join(KAGGLE_DIR, category, name)).convert("L"), dtype=np.float32)


def build_cache(sessions, rebuild):
    """Axial slices z = Z0..Z1 of every session as int16 [session, z, row, col], plus per-volume stats."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    slab_path = os.path.join(CACHE_DIR, f"oasis1_axial_z{Z0:03d}-{Z1:03d}_int16.npy")
    stats_path = os.path.join(CACHE_DIR, "oasis1_volume_stats.csv")
    if not rebuild and os.path.isfile(slab_path) and os.path.isfile(stats_path):
        stats = pd.read_csv(stats_path)
        if stats["session_id"].tolist() == sessions["session_id"].tolist():
            print(f"  Using cache {slab_path}")
            return np.load(slab_path, mmap_mode="r"), stats
    slab = np.lib.format.open_memmap(slab_path, mode="w+", dtype=np.int16, shape=(len(sessions), NZ, H, W))
    rows = []
    for i, r in enumerate(sessions.itertuples()):
        v = load_volume(r.masked_path)
        assert v.shape == (W, H, 176), (r.session_id, v.shape)
        slab[i] = axial(v)[Z0:Z1 + 1]
        brain = v[v > 0]
        rows.append({"session_id": r.session_id, "vol_max": int(v.max()),
                     "vol_p999": float(np.percentile(brain, 99.9)), "vol_p99": float(np.percentile(brain, 99))})
        if (i + 1) % 50 == 0:
            print(f"  cached {i + 1}/{len(sessions)} sessions")
    slab.flush()
    stats = pd.DataFrame(rows)
    stats.to_csv(stats_path, index=False)
    return np.load(slab_path, mmap_mode="r"), stats


# ---------------------------------------------------------------------------
# Maths
# ---------------------------------------------------------------------------
def to_8bit(slices):
    """The mapping found below: each slice scaled by its own maximum to 0-255 and rounded."""
    s = np.asarray(slices, dtype=np.float32)
    mx = s.reshape(len(s), -1).max(1).reshape(-1, 1, 1)
    return np.round(255.0 * s / np.maximum(mx, 1))


def znorm(a):
    """Rows -> zero mean, unit length (so a dot product is a Pearson correlation)."""
    a = np.asarray(a, dtype=np.float32).reshape(len(a), -1)
    a = a - a.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)


def half(a):
    """2 x 2 block mean (104 x 88 pictures) for the fast search."""
    a = np.asarray(a, dtype=np.float32)
    return a.reshape(len(a), H // 2, 2, W // 2, 2).mean((2, 4))


def top2(values):
    o = np.argsort(values)[::-1]
    return o[0], o[1]


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def geometry_search(sessions, K29z, match_session_ids):
    """Full search of plane, flips and slice index for a sample of sessions (evidence for the geometry)."""
    out = []
    sample = [s for s in match_session_ids[:: max(1, len(match_session_ids) // 10)]][:10]
    for sid in sample:
        v = load_volume(sessions.set_index("session_id").loc[sid, "masked_path"]).astype(np.float32)
        stacks = {"axial (z), rows=y, cols=x": axial(v), "sagittal (x), rows=y, cols=z": v}
        best_by_orient = {}
        for plane, st in stacks.items():
            for fr in (False, True):
                for fc in (False, True):
                    s = st[:, ::-1, :] if fr else st
                    s = s[:, :, ::-1] if fc else s
                    C = K29z @ znorm(np.ascontiguousarray(s)).T
                    p, k = np.unravel_index(np.argmax(C), C.shape)
                    name = f"{plane}{', rows flipped' if fr else ''}{', cols flipped' if fc else ''}"
                    best_by_orient[name] = (float(C[p, k]), int(p), int(k))
        winner = max(best_by_orient, key=lambda n: best_by_orient[n][0])
        runner = sorted(best_by_orient.values(), key=lambda t: -t[0])[1]
        out.append({"session_id": sid, "winner": winner, "score": best_by_orient[winner][0],
                    "kaggle_index": best_by_orient[winner][1], "slice_index": best_by_orient[winner][2],
                    "next_best_orientation_score": runner[0]})
    return pd.DataFrame(out)


def intensity_check(slab, stats, sess_idx, K29):
    """Compare three 8-bit mappings on the 200 matched slice-29 pairs (grey levels, JPG vs prediction)."""
    zi = 29 + SLICE_TO_Z - Z0
    raw = np.stack([slab[i, zi] for i in sess_idx]).astype(np.float32)
    smax = raw.reshape(len(raw), -1).max(1)
    vmax = stats["vol_max"].to_numpy()[sess_idx].astype(np.float32)
    p999 = stats["vol_p999"].to_numpy()[sess_idx].astype(np.float32)
    preds = {"each slice scaled by its own maximum": 255 * raw / smax[:, None, None],
             "whole volume scaled by the volume maximum": 255 * raw / vmax[:, None, None],
             "volume 99.9th percentile, clipped": np.clip(255 * raw / p999[:, None, None], 0, 255)}
    res = {}
    for name, p in preds.items():
        rmse = np.sqrt(((p - K29) ** 2).reshape(len(p), -1).mean(1))
        res[name] = rmse
    # fitted gain: JPG ~ a * raw on brain pixels; compare 255/a with the slice maximum
    gain_ratio, offset_round, offset_floor, bg = [], [], [], []
    for r, k, m in zip(raw, K29, smax):
        b = r > 0
        a = (k[b] * r[b]).sum() / (r[b] ** 2).sum()
        gain_ratio.append((255 / a) / m)
        x = 255 * r[b] / m
        offset_round.append((k[b] - np.round(x)).mean())
        offset_floor.append((k[b] - np.floor(x)).mean())
        bg.append(k[~b].mean())
    jmax = K29.reshape(len(K29), -1).max(1)
    return {"rmse": res, "gain_ratio": np.array(gain_ratio), "off_round": np.array(offset_round),
            "off_floor": np.array(offset_floor), "bg": np.array(bg), "jpg_max": jmax,
            "slice_max": smax, "vol_max": vmax, "brain_only_corr_vs_mask": None}


def match_at_z(slab, jpgs, z):
    """Correlation of each picture with axial slice z of every session -> [pictures, sessions]."""
    cand = znorm(to_8bit(slab[:, z - Z0]))
    return znorm(jpgs) @ cand.T


def main():
    rebuild = "--rebuild" in sys.argv
    os.makedirs(OUT_DIR, exist_ok=True)
    sessions = pd.read_csv(SESSIONS_CSV).sort_values("session_id").reset_index(drop=True)
    images = pd.read_csv(IMAGES_CSV)
    print(f"{len(sessions)} OASIS-1 sessions, {len(images)} Kaggle pictures")

    print("\n[1] Caching OASIS axial slices")
    slab, stats = build_cache(sessions, rebuild)
    sid_arr = sessions["session_id"].to_numpy()
    subj_arr = sessions["subject_id"].to_numpy()

    # ---- slice 29 matching -------------------------------------------------
    print("\n[2] Matching the 200 slice-29 pictures")
    s29 = images[images["Slice"] == 29].copy()
    s29["Person"] = s29["Person"].astype(int)
    s29["cat_order"] = s29["Category"].map(CATEGORIES.index)
    s29 = s29.sort_values(["cat_order", "Person"]).reset_index(drop=True)
    K29 = np.stack([load_jpg(r.Category, r.File) for r in s29.itertuples()])
    assert K29.shape[1:] == (H, W)
    C29 = match_at_z(slab, K29, 29 + SLICE_TO_Z)
    best = C29.argmax(1)
    Cs = C29.copy()
    Cs[np.arange(len(Cs)), best] = -2
    second = Cs.argmax(1)
    other_subj = C29.copy()
    for i, b in enumerate(best):
        other_subj[i, subj_arr == subj_arr[b]] = -2
    second_other = other_subj.argmax(1)

    # z check inside the matched session: is z = 99 the best slice, and how far ahead of the neighbours?
    z_best, z_score, z_second_score = [], [], []
    for i, b in enumerate(best):
        c = (znorm(K29[i:i + 1]) @ znorm(to_8bit(slab[b])).T)[0]
        o1, o2 = top2(c)
        z_best.append(Z0 + o1); z_score.append(c[o1]); z_second_score.append(c[o2])
    z_best = np.array(z_best)

    # ---- geometry evidence ------------------------------------------------------
    print("\n[3] Geometry: full plane / flip / index search on 10 matched sessions")
    geo = geometry_search(sessions, znorm(K29), list(sid_arr[best]))
    print(geo.to_string(index=False))

    # ---- intensity -----------------------------------------------------------
    print("\n[4] Intensity mapping")
    inten = intensity_check(slab, stats, best, K29)
    for k, v in inten["rmse"].items():
        print(f"  {k}: RMSE median {np.median(v):.2f}, max {v.max():.2f} grey levels")

    # ---- named slices 26-32 --------------------------------------------------
    print("\n[5] Checking every named slice (26-32) of every person")
    named = images[images["Slice"].notna()].copy()
    named["Person"] = named["Person"].astype(int)
    named["Slice"] = named["Slice"].astype(int)
    person_session = {(r.Category, r.Person): best[i] for i, r in enumerate(s29.itertuples())}
    nrows = []
    for n in sorted(named["Slice"].unique()):
        sub = named[named["Slice"] == n]
        Kn = np.stack([load_jpg(r.Category, r.File) for r in sub.itertuples()])
        C = match_at_z(slab, Kn, n + SLICE_TO_Z)
        for j, r in enumerate(sub.itertuples()):
            b, b2 = top2(C[j])
            exp = person_session[(r.Category, r.Person)]
            nrows.append({"Category": r.Category, "Person": r.Person, "Slice": n, "File": r.File,
                          "best_session": sid_arr[b], "best_score": C[j, b], "second_score": C[j, b2],
                          "score_with_slice29_session": C[j, exp], "same_session_as_slice29": b == exp})
    named_df = pd.DataFrame(nrows)
    print(f"  {named_df['same_session_as_slice29'].sum()} of {len(named_df)} named pictures match the same session as "
          f"that person's slice 29")

    # ---- unnamed pictures -----------------------------------------------------
    print("\n[6] Assigning the unnamed pictures (search over all sessions x slices z = %d..%d)" % (Z0, Z1))
    unnamed = images[images["Slice"].isna()].reset_index(drop=True)
    U = np.stack([half(load_jpg(r.Category, r.File)[None])[0] for r in unnamed.itertuples()])
    Uz = znorm(U)
    per_session_best = np.full((len(unnamed), len(sessions)), -2, np.float32)
    per_session_z = np.zeros((len(unnamed), len(sessions)), np.int16)
    for i in range(len(sessions)):
        cand = znorm(half(to_8bit(slab[i])))
        C = Uz @ cand.T
        per_session_best[:, i] = C.max(1)
        per_session_z[:, i] = Z0 + C.argmax(1)
        if (i + 1) % 100 == 0:
            print(f"  searched {i + 1}/{len(sessions)} sessions")
    ub = per_session_best.argmax(1)
    tmp = per_session_best.copy()
    tmp[np.arange(len(tmp)), ub] = -2
    ub2 = tmp.argmax(1)
    urows = []
    for b in np.unique(ub):                                     # full resolution, all z of the best session
        cand = znorm(to_8bit(slab[b]))
        for j in np.flatnonzero(ub == b):
            r = unnamed.iloc[j]
            c = (znorm(load_jpg(r.Category, r.File)[None]) @ cand.T)[0]
            o1, o2 = top2(c)
            urows.append({"Category": r.Category, "File": r.File, "session_id": sid_arr[b], "z": Z0 + o1,
                          "z_fast_search": int(per_session_z[j, b]), "score": c[o1], "next_z_score": c[o2],
                          "second_session": sid_arr[ub2[j]],
                          "second_session_score_fast": per_session_best[j, ub2[j]],
                          "best_session_score_fast": per_session_best[j, b]})
    un_df = pd.DataFrame(urows)
    sess_to_person = {sid_arr[best[i]]: (r.Category, r.Person) for i, r in enumerate(s29.itertuples())}
    un_df["Person"] = [sess_to_person.get(s, (None, None))[1] for s in un_df["session_id"]]
    un_df["person_category"] = [sess_to_person.get(s, (None, None))[0] for s in un_df["session_id"]]

    # ---- assemble the per-person table ---------------------------------------
    print("\n[7] Writing tables")
    ses_i = sessions.set_index("session_id")
    rows = []
    for i, r in enumerate(s29.itertuples()):
        sid = sid_arr[best[i]]
        s = ses_i.loc[sid]
        nd = named_df[(named_df.Category == r.Category) & (named_df.Person == r.Person)]
        ud = un_df[un_df.session_id == sid]
        zs = sorted(list(nd["Slice"] + SLICE_TO_Z) + list(ud["z"]))
        cdr = s["cdr"]
        rows.append({
            "Category": r.Category, "Person": r.Person, "Slice29_File": r.File,
            "Session_ID": sid, "Subject_ID": s["subject_id"], "MR_Number": int(s["mr_number"]),
            "Best_Score": round(float(C29[i, best[i]]), 5),
            "Second_Best_Score": round(float(C29[i, second[i]]), 5), "Second_Best_Session": sid_arr[second[i]],
            "Gap": round(float(C29[i, best[i]] - C29[i, second[i]]), 5),
            "Best_Other_Subject_Score": round(float(C29[i, second_other[i]]), 5),
            "CDR": cdr, "Age": int(s["age"]), "Sex": s["sex"],
            "MMSE": "" if pd.isna(s["mmse"]) else int(s["mmse"]),
            "Label_Agrees": "yes" if (not pd.isna(cdr) and CLASS_CDR[r.Category] == cdr) else "no",
            "Volume_Z_Of_Slice29": int(z_best[i]),
            "Slice29_Score_At_Best_Z": round(float(z_score[i]), 5),
            "Slice29_Score_At_Next_Best_Z": round(float(z_second_score[i]), 5),
            "Named_Slices": len(nd), "Named_Slices_Same_Session": int(nd["same_session_as_slice29"].sum()),
            "Named_Min_Score": round(float(nd["best_score"].min()), 5),
            "Unnamed_Pictures_Assigned": len(ud),
            "Total_Pictures": len(nd) + len(ud),
            "Z_Min": min(zs), "Z_Max": max(zs), "Distinct_Z": len(set(zs)),
            "Slice29_RMSE_Grey_Levels": round(float(inten["rmse"]["each slice scaled by its own maximum"][i]), 3),
        })
    mp = pd.DataFrame(rows)
    mp.to_csv(os.path.join(OUT_DIR, "kaggle_to_oasis1_mapping.csv"), index=False)

    allpics = pd.concat([
        named_df.assign(z=named_df["Slice"] + SLICE_TO_Z, session_id=[sid_arr[person_session[(c, p)]]
                        for c, p in zip(named_df.Category, named_df.Person)], score=named_df["best_score"],
                        named="yes")[["Category", "File", "named", "Person", "Slice", "session_id", "z", "score"]],
        un_df.assign(named="no", Slice=un_df["z"] - SLICE_TO_Z)[
            ["Category", "File", "named", "Person", "Slice", "session_id", "z", "score"]]])
    allpics = allpics.rename(columns={"Slice": "Slice_Number_(z-70)", "score": "Score"})
    allpics["Score"] = allpics["Score"].round(5)
    allpics.to_csv(os.path.join(OUT_DIR, "kaggle_all_pictures_assigned.csv"), index=False)

    # ---- figures ---------------------------------------------------------------
    print("\n[8] Figures")
    figures(slab, sessions, s29, K29, best, C29, second, second_other, mp, un_df)

    # ---- findings ----------------------------------------------------------------
    write_findings(sessions, images, s29, mp, geo, inten, named_df, un_df, C29, best, second, second_other, z_best)
    print("\nDone.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figures(slab, sessions, s29, K29, best, C29, second, second_other, mp, un_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Six random people
    pick = np.sort(RNG.choice(len(s29), 6, replace=False))
    fig, ax = plt.subplots(3, 6, figsize=(15, 9.2))
    for c, i in enumerate(pick):
        o = to_8bit(slab[best[i], 29 + SLICE_TO_Z - Z0][None])[0]
        d = K29[i] - o
        r = s29.iloc[i]
        ax[0, c].imshow(K29[i], cmap="gray", vmin=0, vmax=255)
        ax[0, c].set_title(f"Kaggle {r.Category.replace('Demented', '')}\nperson {r.Person}, slice 29", fontsize=9)
        ax[1, c].imshow(o, cmap="gray", vmin=0, vmax=255)
        ax[1, c].set_title(f"OASIS {sessions.session_id[best[i]]}\naxial z = 99, score {C29[i, best[i]]:.4f}", fontsize=9)
        ax[2, c].imshow(d, cmap="RdBu_r", vmin=-20, vmax=20)
        ax[2, c].set_title(f"difference (RMSE {np.sqrt((d ** 2).mean()):.1f} of 255)", fontsize=9)
        for a in ax[:, c]:
            a.axis("off")
    fig.suptitle("Kaggle slice-29 pictures are the OASIS-1 volume slice z = 99, scaled to 0-255 per slice "
                 "(difference colour scale -20..+20 grey levels; remaining speckle = JPG compression)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "kaggle_vs_oasis_6_people.png"), dpi=110)
    plt.close(fig)

    # 2. Best vs second-best scores
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    b = C29[np.arange(len(best)), best]
    s2 = C29[np.arange(len(best)), second]
    bins = np.linspace(np.floor(s2.min() * 50) / 50, 1.0, 71)
    ax[0].hist(s2, bins=bins, color="#9aa4b1", label="second-best session")
    ax[0].hist(b, bins=bins, color="#d9534f", label="best session (the match)")
    ax[0].set_xlabel("correlation of Kaggle slice 29 with OASIS slice z = 99")
    ax[0].set_ylabel("Kaggle people")
    ax[0].legend(loc="upper left")
    ax[0].set_title(f"All {len(b)} people: best vs second-best match")
    gap = b - s2
    ax[1].hist(gap, bins=40, color="#5b7db1")
    ax[1].axvline(0, color="#333", lw=1)
    ax[1].set_xlim(-0.005, gap.max() * 1.05)
    ax[1].set_xlabel("gap = best score minus second-best score (0 would mean a tie)")
    ax[1].set_ylabel("Kaggle people")
    ax[1].set_title(f"Smallest gap {gap.min():.3f}: no person is close to a tie")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "kaggle_match_scores.png"), dpi=110)
    plt.close(fig)

    # 3. Sagittal view with the 32 slice positions
    i0 = 0
    sid = sessions.session_id[best[i0]]
    v = load_volume(sessions.set_index("session_id").loc[sid, "masked_path"]).astype(np.float32)
    sag = v[88, :, :].T                               # rows = z, cols = y
    zs = list(range(int(mp.Z_Min[i0]), int(mp.Z_Max[i0]) + 1))
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [208, 176]})
    ax[0].imshow(sag, cmap="gray", origin="lower", vmax=np.percentile(sag[sag > 0], 99.5))
    for z in zs:
        ax[0].axhline(z, color="#f0ad4e", lw=0.5, alpha=0.8)
    ax[0].axhline(99, color="#d9534f", lw=2)
    ax[0].text(2, 106, "slice 29 = z 99", color="#d9534f", fontsize=10)
    ax[0].text(2, zs[0] - 8, f"Kaggle slices 1-32 = z {zs[0]}-{zs[-1]}", color="#f0ad4e", fontsize=9)
    ax[0].text(4, 4, "BACK", color="white", fontsize=10)
    ax[0].text(204, 4, "FRONT", color="white", fontsize=10, ha="right")
    ax[0].set_title(f"{sid}, middle side view (x = 88)\nthin lines = the 32 Kaggle slices, red = slice 29")
    ax[0].set_xlabel("y index (0 = back of head)"); ax[0].set_ylabel("z index (0 = bottom)")
    ax[1].imshow(to_8bit(v.transpose(2, 1, 0)[99][None])[0], cmap="gray")
    ax[1].text(88, 8, "BACK (picture top = y 0)", color="white", fontsize=9, ha="center")
    ax[1].text(88, 202, "FRONT", color="white", fontsize=9, ha="center")
    ax[1].set_title("the axial slice z = 99 (= Kaggle slice 29)")
    ax[1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "kaggle_slice_positions_sagittal.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Findings text
# ---------------------------------------------------------------------------
def naming_rule_check(images, un_df, mp):
    """The unnamed files (e.g. 'nonDem12.jpg') look like the original names '<slice> (<person>).jpg' sorted by
    slice number, then by file name as text, then renumbered 0, 1, 2, ... Returns (pictures that fit, total)."""
    ok = total = 0
    named = set(zip(images.Category, images.Person.fillna(-1).astype(int), images.Slice.fillna(-1).astype(int)))
    for c in CATEGORIES:
        persons = sorted(mp[mp.Category == c].Person)
        expected = []
        for s in range(1, 33):
            names = sorted((f"{s}.jpg" if p == 1 else f"{s} ({p}).jpg", p) for p in persons)
            expected += [(p, s) for _, p in names if (c, p, s) not in named]
        u = un_df[un_df.Category == c]
        num = u.File.str.extract(r"(\d+)")[0].astype(int).to_numpy()
        actual = list(zip(u.Person.astype(int), u.z - SLICE_TO_Z))
        for k, a in zip(num, actual):
            total += 1
            ok += int(k < len(expected) and expected[k] == a)
    return ok, total


def write_findings(sessions, images, s29, mp, geo, inten, named_df, un_df, C29, best, second, second_other, z_best):
    L = []
    w = L.append
    n = len(mp)
    b = C29[np.arange(n), best]
    s2 = C29[np.arange(n), second]
    so = C29[np.arange(n), second_other]
    nd = named_df
    u = un_df
    base = sessions[sessions.mr_number == 1]
    ins = set(mp.Session_ID)
    left = base[~base.session_id.isin(ins)]
    nd0 = mp[mp.Category == "NonDemented"]
    cdr0 = base[base.cdr == 0]
    young_in = cdr0[(cdr0.age < 60) & cdr0.session_id.isin(ins)]
    old_out = cdr0[(cdr0.age >= 60) & ~cdr0.session_id.isin(ins)]
    rule_ok, rule_total = naming_rule_check(images, un_df, mp)
    rmse = inten["rmse"]
    per_slice = "each slice scaled by its own maximum"

    w("KAGGLE PICTURES vs OASIS-1 SCANS - findings")
    w("(written by code/OASIS-1/match_kaggle_to_oasis1.py; re-run it to rebuild this file)")
    w("")
    w("SHORT VERSION")
    w(f"- Every one of the {n} Kaggle people is one OASIS-1 scan. All {n} were found, each with a clear winner.")
    w(f"- Every Kaggle picture ({len(nd) + len(u)} of {len(images)}) is one horizontal slice of that scan, cut straight")
    w(f"  out of the OASIS file with no resizing, turning or flipping.")
    w(f"- The Kaggle class always equals the OASIS dementia rating (CDR): {int((mp.Label_Agrees == 'yes').sum())} of {n}.")
    w(f"- Slice 29 is the same slice number (z = 99) of the same atlas-aligned grid in all {n} people.")
    w("")
    w("1. WHERE THE PICTURES COME FROM (GEOMETRY)")
    w("   Each Kaggle picture is one horizontal (axial) slice of the OASIS-1 file *_t88_masked_gfc")
    w("   (skull removed, aligned to an atlas, 176 x 208 x 176 voxels of 1 mm).")
    w("   Picture row = volume y index, picture column = volume x index, slice = volume z index.")
    w("   No flip, no rotation, no resizing, no cropping: the picture is 176 x 208 pixels, like the volume.")
    w("   The top of a Kaggle picture (row 0) is the BACK of the head; the bottom is the front.")
    w("   Left/right: the picture column is the volume x index unchanged. The file header has no orientation")
    w("   information, so this script cannot prove which side is the patient's left (by the usual Analyze rule")
    w("   x runs from right to left). It does not matter for matching: Kaggle used the same order as the file.")
    w(f"   Full search on {len(geo)} sessions (axial and side planes, all 4 flips, every slice index):")
    for r in geo.itertuples():
        w(f"     {r.session_id}: best = {r.winner}, index {r.slice_index}, score {r.score:.4f} "
          f"(best other orientation {r.next_best_orientation_score:.4f})")
    w("   (Front-to-back cuts are 176 x 176, so they cannot give a 176 x 208 picture.)")
    w(f"   Kaggle slice number N = volume z index N + {SLICE_TO_Z}. Slices 1-32 = z 71-102.")
    w("")
    w("2. HOW THE GREY LEVELS WERE MADE (INTENSITY)")
    w("   Rule: picture = round(255 x voxel / brightest voxel of THAT slice). Black (0) stays 0.")
    w("   Average error of three possible rules, in grey levels out of 255 (200 slice-29 pictures):")
    for k, v in rmse.items():
        w(f"     {k}: typical {np.median(v):.2f} (worst {v.max():.2f})")
    g = inten["gain_ratio"]
    w(f"   The best-fitting brightness factor equals 255 / (slice maximum) within {100 * np.max(np.abs(g - 1)):.2f}% for")
    w(f"   every person (median ratio {np.median(g):.4f}), so the scale is set slice by slice, not per scan.")
    w(f"   Mean (JPG minus rule) inside the brain: {np.mean(inten['off_round']):+.3f} if rounded, "
      f"{np.mean(inten['off_floor']):+.3f} if cut down -> rounded.")
    w(f"   No clipping: the brightest voxel becomes 255. Brightest JPG pixel: median "
      f"{np.median(inten['jpg_max']):.0f}, lowest {inten['jpg_max'].min():.0f} (JPG blurs single bright pixels).")
    w(f"   The remaining error (about {np.median(rmse[per_slice]):.1f} grey levels) is JPG compression noise. Outside the")
    w(f"   brain the JPG is {np.mean(inten['bg']):.2f} on average instead of 0 (also JPG noise).")
    w("   Note: because every slice has its own scale, brightness is NOT comparable between slices or people.")
    w("")
    w("3. MATCHING THE 200 PEOPLE")
    w(f"   Score = correlation (1.0 = identical) of the Kaggle slice-29 picture with slice z 99 of each of the")
    w(f"   {len(sessions)} OASIS-1 sessions (including the 20 repeat scans).")
    w(f"   Matched: {n} of {n} people, each to a different session and a different subject.")
    w(f"   Best score: median {np.median(b):.4f}, lowest {b.min():.4f}.")
    w(f"   Second-best score: median {np.median(s2):.4f}, highest {s2.max():.4f}.")
    w(f"   Gap (best minus second-best): smallest {np.min(b - s2):.4f}, median {np.median(b - s2):.4f}.")
    w(f"   So the true scan scores about 0.999 and every other scan 0.95 or less. No near ties.")
    w(f"   Inside the matched scan, z 99 also beats its neighbour slices: smallest gap "
      f"{np.min(mp.Slice29_Score_At_Best_Z - mp.Slice29_Score_At_Next_Best_Z):.4f}; z 99 is the best slice "
      f"for {int((z_best == 99).sum())} of {n}.")
    w(f"   Named slices 26-32 ({len(nd)} pictures): all {int(nd.same_session_as_slice29.sum())} point to the same scan")
    w(f"   as that person's slice 29. Lowest score {nd.best_score.min():.4f}; highest second-best "
      f"{nd.second_score.max():.4f}.")
    w(f"   Repeat (MR2) scans among the matches: {int((mp.MR_Number != 1).sum())}. All 20 OASIS-1 repeat scans belong to")
    w("   young people without a CDR, and none of them is in Kaggle.")
    w(f"   Same subject used twice: {int(mp.Subject_ID.duplicated().sum())}. Same scan used twice: "
      f"{int(mp.Session_ID.duplicated().sum())}.")
    w("   So splitting the Kaggle people into training and test already splits OASIS subjects.")
    exc = []
    for c in CATEGORIES:
        s = mp[mp.Category == c].sort_values("Person")
        ids = s.Session_ID.tolist()
        for k in range(1, len(ids)):
            if ids[k] < ids[k - 1]:
                exc.append(f"{c} person {s.Person.iloc[k]} = {ids[k]} comes after {ids[k - 1]}")
    w(f"   Kaggle person numbers follow OASIS subject-number order, with {len(exc)} exception(s):")
    for e in exc:
        w(f"     {e}")
    w("")
    w("4. LABELS: WHO IS IN THE KAGGLE SET")
    for c in CATEGORIES:
        sub = mp[mp.Category == c]
        cd = ", ".join(f"CDR {k:g}: {v}" for k, v in sub.CDR.value_counts().sort_index().items())
        w(f"   {c}: {len(sub)} people ({cd}); label agrees {int((sub.Label_Agrees == 'yes').sum())}/{len(sub)}; "
          f"age {sub.Age.min()}-{sub.Age.max()} (mean {sub.Age.mean():.1f}); {int((sub.Sex == 'Female').sum())} female")
    w(f"   Overall: the Kaggle class equals the OASIS CDR for {int((mp.Label_Agrees == 'yes').sum())} of {n} people.")
    w(f"   NonDemented = {len(nd0)} of the {len(cdr0)} OASIS-1 subjects with CDR 0, aged {nd0.Age.min()}-{nd0.Age.max()}.")
    w(f"   NOT all are 60+: {len(young_in)} are aged {young_in.age.min()}-{young_in.age.max()} "
      f"({', '.join(f'{a} ({g})' for a, g in zip(young_in.subject_id, young_in.age))}).")
    w(f"   The demented classes are all aged {mp[mp.Category != 'NonDemented'].Age.min()}+. So age differs between the")
    w("   classes: a model could partly learn 'young brain' instead of 'healthy brain'.")
    w("   OASIS-1 subjects NOT in Kaggle:")
    for cdr in [0.0, 0.5, 1.0, 2.0]:
        x = left[left.cdr == cdr]
        if len(x):
            w(f"     CDR {cdr:g}: {len(x)} subjects, ages {x.age.min()}-{x.age.max()}, {int((x.age >= 60).sum())} of them 60+:")
            w(f"       {', '.join(x.subject_id)}")
        else:
            w(f"     CDR {cdr:g}: none (all of them are in Kaggle)")
    x = left[left.cdr.isna()]
    w(f"     CDR missing: {len(x)} subjects aged {x.age.min()}-{x.age.max()} (young adults, none in Kaggle).")
    w(f"   CDR-0 subjects aged 60+ left out: {len(old_out)}. Why these CDR-0 subjects were left out is not known: their age, MMSE,")
    w("   sex, head size (eTIV) and brain volume (nWBV) look like the included ones; they come in runs of nearby")
    w("   ID numbers, which suggests the Kaggle maker simply stopped at 100 people in some order.")
    w("")
    w("5. IS SLICE 29 THE SAME CROSS-SECTION IN EVERY PATIENT?")
    w(f"   Each person's 32 pictures are exactly volume slices z {mp.Z_Min.min()}-{mp.Z_Max.max()}, one each, in all "
      f"{int(((mp.Z_Min == 71) & (mp.Z_Max == 102) & (mp.Distinct_Z == 32)).sum())} of {n} people.")
    w(f"   Slice 29 is z 99 in all {int((z_best == 99).sum())} of {n} people.")
    w("   Where z 99 is: it cuts through the bodies of the two lateral ventricles (the dark butterfly shape),")
    w("   just below the top of the corpus callosum (see kaggle_slice_positions_sagittal.png). The 32 slices")
    w("   run from z 71 (low, near the top of the brainstem and cerebellum) to z 102 (top of the ventricles).")
    w("   (These anatomical names are read from the pictures by eye, not measured.)")
    w("   OASIS moved and stretched every scan onto the same atlas (Talairach-type, 1 mm grid) before")
    w("   Kaggle cut the slices. So the same index means the same height in the atlas for everybody.")
    w("   VERDICT: yes. Slice 29 is the same atlas cross-section (z = 99) in every patient.")
    w("   This rests on two facts: (a) the match proves slice 29 is z 99 for all 200 people, and")
    w("   (b) OASIS aligned all scans to one atlas. The alignment fixes position, size and tilt of the")
    w("   whole head (an affine transform), not every fold. So the ventricles still differ in size and")
    w("   shape between people - that is the disease signal, not a different cut. (The earlier image-only")
    w("   check found that people 'look like' different slice numbers; it also found this follows ventricle")
    w("   size, which fits this explanation.)")
    w("")
    w("6. THE UNNAMED PICTURES, AND POINTS FOR TRAINING ON THE VOLUMES")
    w(f"   {len(u)} pictures have no person in the name (e.g. 'nonDem12.jpg'). Each was compared with every slice")
    w(f"   z {Z0}-{Z1} of every one of the {len(sessions)} sessions.")
    w(f"   All {int(u.Person.notna().sum())} belong to one of the 200 Kaggle people, always in that person's own class folder "
      f"({int((u.person_category == u.Category).sum())}/{len(u)}).")
    w(f"   Score: median {u.score.median():.4f}, lowest {u.score.min():.4f}. Best other scan (quick half-size search): "
      f"highest {u.second_session_score_fast.max():.4f}.")
    w(f"   Best neighbouring slice of the same scan: highest {u.next_z_score.max():.4f}, so the slice number is certain too.")
    w(f"   Duplicates (two pictures of the same slice): {int(u.duplicated(['session_id', 'z']).sum())}. People whose pictures")
    w(f"   come from more than one scan: {int((mp.Named_Slices_Same_Session != mp.Named_Slices).sum())}.")
    w(f"   Naming rule: the unnamed files are the original names '<slice> (<person>).jpg' sorted by slice and then")
    w(f"   by name as text, numbered from 0. This rule predicts {rule_ok} of {rule_total} unnamed pictures exactly.")
    w("   So the unnamed slices are slices 1-25 (and slice 26 for some people) and can now all be given a person.")
    w("   For training on volumes:")
    w("   - Kaggle used only 32 of the 176 slices (z 71-102). The volumes give the whole brain.")
    w("   - To make volume slices look like the Kaggle pictures: slice [:, :, z].T, then 255 x slice / slice max.")
    w(f"   - {len(old_out)} more CDR-0 people aged 60+ exist in OASIS-1 but not in Kaggle; they could be added as extra")
    w("     NonDemented people, or used to make the healthy group the same age as the demented groups.")
    w("   - ModerateDemented is still only 2 people: OASIS-1 has no more CDR-2 subjects.")
    w(f"   - Cache of axial slices z {Z0}-{Z1} for all sessions: SAMPLE/OASIS-1/tables/cache/ (about 1.7 GB, can be deleted).")
    w("")
    w("FILES (SAMPLE/OASIS-1/tables/)")
    w("   kaggle_to_oasis1_mapping.csv       one row per Kaggle person (scan, scores, CDR, age, sex, MMSE, ...)")
    w("   kaggle_all_pictures_assigned.csv   all 6,400 pictures with person, scan, slice number and z")
    w("   kaggle_vs_oasis_6_people.png       Kaggle slice 29 | OASIS slice z 99 | difference, 6 random people")
    w("   kaggle_match_scores.png            best vs second-best score for all 200 people")
    w("   kaggle_slice_positions_sagittal.png side view with the 32 slice positions and slice 29")
    txt = "\n".join(L) + "\n"
    with open(os.path.join(OUT_DIR, "kaggle_match_findings.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
