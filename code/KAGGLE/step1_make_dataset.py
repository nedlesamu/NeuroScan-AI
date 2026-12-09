"""
Step 1 - The Dataset: Count It, Use One Image per Person, Split the People 80/20
===============================================================================
SAMPLE/KAGGLE/OriginalDataset holds 6,400 images from 200 people: 32
horizontal slices per person on average (every category divides exactly), each
person's from one brain scan. Neighboring slices of the same person look almost
the same, so the project uses each person only ONCE.

File names like "29 (5).jpg" give the slice number (29) and the person (5)
within the category ("29.jpg" is person 1). Slices 27-32 are named this way for
every person, slice 26 for 79 people (1,279 images). The other 5,121 images are
named like "nonDem12.jpg", which does not say whose they are, so they are not
used. (Image similarity shows they are neighboring slices of the same scans.)

This script:
  1. Counts the images and the people in each category.
  2. Takes ONE image per person: slice 29 (named for every person; checked).
  3. For each trial (seed = trial x 42), splits the PEOPLE of each category
     80% training / 20% test. ModerateDemented has only 2 people: 1 and 1.
  4. (No validation people: every training person is used for training.)

Outputs:
  SAMPLE/KAGGLE/dataset/dataset_summary.csv        people and images per category, split sizes
  SAMPLE/KAGGLE/dataset/all_images.csv             all 6,400 files: category, person and slice
                                             (when the name says), and whether it is used
  SAMPLE/KAGGLE/dataset/one_person_32_slices.png   one person's 32 slices, in order
  SAMPLE/KAGGLE/UsedPictures/<category>/                   copies of the 200 pictures used (slice 29, one per person)
  SAMPLE/KAGGLE/splits/trial_N_split.csv           the 200 images used, each marked train or test, and
                                             its role (test or training);
                                             test rows in the same order as that trial's CSV

USAGE:
    python code/KAGGLE/step1_make_dataset.py
"""

import os
import re
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from common import (CATEGORIES, DATA_DIR, DATASET_DIR, NUM_TRIALS, PROJECT_DIR, RANDOM_SEED_BASE, ROLE_TEST, ROLE_TRAIN,
                    SLICE_USED, SPLITS_DIR, TEST_FRACTION)

NAMED = re.compile(r"(\d+)(?: \((\d+)\))?\.jpg")     # "29 (5).jpg" -> slice 29 of person 5
SAME_PERSON = 24.3      # pixel difference below which two slices count as neighbors in one brain


def scan_dataset():
    """Every image file, with the person and slice when the file name gives them."""
    rows = []
    for category in CATEGORIES:
        for name in sorted(os.listdir(os.path.join(DATASET_DIR, category))):
            m = NAMED.fullmatch(name)
            rows.append({"Category": category, "File": name,
                         "Person": int(m.group(2) or 1) if m else None,
                         "Slice": int(m.group(1)) if m else None})
    return pd.DataFrame(rows).astype({"Person": "Int64", "Slice": "Int64"})


def test_people(n_people):
    """20% of a category's people are test people (at least 1)."""
    return max(1, int(round(TEST_FRACTION * n_people)))


def summarize(images):
    rows = []
    for category in CATEGORIES:
        sub = images[images["Category"] == category]
        people = sub["Person"].dropna().nunique()
        named = int(sub["Person"].notna().sum())
        n_train = people - test_people(people)
        rows.append({"Category": category, "People": people, "Images": len(sub),
                     "Images per person (average)": len(sub) / people,
                     "Images named with person (slices 26-32)": named,
                     "People whose slice 26 is named": int((sub["Slice"] == 26).sum()),
                     "Images without a person in the name": len(sub) - named,
                     "Images used (slice 29, one per person)": people,
                     "Images not used": len(sub) - people,
                     "Training people per trial": n_train,
                     "Test people per trial": test_people(people)})
    df = pd.DataFrame(rows)
    total = df.drop(columns="Category").sum()
    total["Images per person (average)"] = total["Images"] / total["People"]
    out = pd.concat([df, pd.DataFrame([{"Category": "Total", **total}])], ignore_index=True)
    counts = [c for c in out.columns if c not in ("Category", "Images per person (average)")]
    out[counts] = out[counts].astype(int)
    out["Images per person (average)"] = out["Images per person (average)"].round(1)
    return out


def make_splits(used):
    """For each trial, split the people of every category 80/20 into training and test."""
    os.makedirs(SPLITS_DIR, exist_ok=True)
    class_num = {c: i + 1 for i, c in enumerate(CATEGORIES)}
    for trial in range(1, NUM_TRIALS + 1):
        rng = np.random.RandomState(trial * RANDOM_SEED_BASE)
        parts = []
        for category in CATEGORIES:
            people = used[used["Category"] == category].sort_values("Person").reset_index(drop=True)
            test = set(rng.permutation(len(people))[:test_people(len(people))])
            parts.append(people.assign(Split=["test" if i in test else "train" for i in range(len(people))]))
        split = pd.concat(parts)
        split["order"] = split["Split"].map({"train": 0, "test": 10}) + split["Category"].map(class_num)
        split = split.sort_values(["order", "Person"])[["Split", "Category", "Person", "File"]]
        is_train = (split["Split"] == "train").to_numpy()
        role = np.where(is_train, ROLE_TRAIN, ROLE_TEST).astype(object)
        split["Role"] = role
        split.to_csv(os.path.join(SPLITS_DIR, f"trial_{trial}_split.csv"), index=False)
        print(f"  Trial {trial}: {is_train.sum()} training people / {(~is_train).sum()} test people")


def copy_used_pictures(used):
    """Copy the 200 pictures used (slice 29, one per person) into SAMPLE/KAGGLE/UsedPictures, in the same
    category folders and with the same file names. The originals are left where they are."""
    import shutil
    root = os.path.join(PROJECT_DIR, "SAMPLE", "KAGGLE", "UsedPictures")
    for r in used.itertuples():
        folder = os.path.join(root, r.Category)
        os.makedirs(folder, exist_ok=True)
        shutil.copy2(os.path.join(DATASET_DIR, r.Category, r.File), os.path.join(folder, r.File))
    print(f"  Copied {len(used)} pictures to {root}")


def one_person_figure(images):
    """Draw NonDemented person 1: the unnamed slices that belong to them (matched and put in
    order by image similarity), then their named slices (26 or 27 to 32)."""
    category = "NonDemented"
    folder = os.path.join(DATASET_DIR, category)

    def vector(name):
        im = Image.open(os.path.join(folder, name)).convert("L").resize((88, 104), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32).ravel()

    def difference(A, B):                       # root-mean-square pixel difference, every pair
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0) / A.shape[1])

    sub = images[images["Category"] == category]
    unnamed = sub[sub["Person"].isna()]["File"].tolist()
    named = sub[sub["Person"].fillna(0) == 1].sort_values("Slice")["File"].tolist()
    U = np.stack([vector(f) for f in unnamed])
    D = difference(U, U)
    group = connected_components(csr_matrix(D < SAME_PERSON), directed=False)[1]
    start = int(difference(vector(named[0])[None], U)[0].argmin())      # the slice next to slice 26
    left = set(np.where(group == group[start])[0]) - {start}
    order = [start]
    while left:                                 # walk away from slice 26, always to the most similar slice
        nxt = min(left, key=lambda m: D[order[-1], m])
        order.append(nxt)
        left.remove(nxt)
    tiles = [(unnamed[m], None) for m in reversed(order)] + [(f, f.split()[0].split(".")[0]) for f in named]

    W, H, PAD, TOP = 176, 208, 6, 92
    img = Image.new("RGB", (8 * (W + PAD) + PAD, TOP + 4 * (H + PAD) + PAD), "white")
    draw = ImageDraw.Draw(img)
    big = small = ImageFont.load_default()
    for bold_font, plain_font in (("segoeuib.ttf", "segoeui.ttf"), ("Arial Bold.ttf", "Arial.ttf")):   # Windows, then Mac
        try:
            big, small = ImageFont.truetype(bold_font, 26), ImageFont.truetype(plain_font, 18)
            break
        except OSError:
            pass
    first = tiles[len(order)][1]                # lowest named slice of this person (26 or 27)
    draw.text((PAD, 8), f"One person's {len(tiles)} MRI slices (one scan, NonDemented)", font=big, fill="#0b0b0b")
    draw.text((PAD, 46), "Neighboring horizontal cuts through the same brain, in order. Orange = slices named "
              f"with the person ({first}-32); the project uses only slice {SLICE_USED}.", font=small, fill="#52514e")
    for i, (name, slice_no) in enumerate(tiles):
        x, y = PAD + (i % 8) * (W + PAD), TOP + (i // 8) * (H + PAD)
        img.paste(Image.open(os.path.join(folder, name)).convert("RGB"), (x, y))
        draw.text((x + 6, y + 4), f"slice {slice_no}" if slice_no else "no person in name", font=small,
                  fill="#eb6834" if slice_no else "#c3c2b7")
        if slice_no:
            draw.rectangle([x - 3, y - 3, x + W + 2, y + H + 2], outline="#eb6834", width=4 if slice_no != str(SLICE_USED) else 7)
    img.save(os.path.join(DATA_DIR, "one_person_32_slices.png"))
    print(f"  One person: {len(order)} unnamed + {len(named)} named slices = {len(tiles)} slices")


def main():
    images = scan_dataset()
    summary = summarize(images)
    used = images[images["Slice"].fillna(0) == SLICE_USED]
    assert len(used) == summary["People"].iloc[-1] and not used.duplicated(["Category", "Person"]).any(), \
        "every person should have exactly one slice 29"

    os.makedirs(DATA_DIR, exist_ok=True)
    summary.to_csv(os.path.join(DATA_DIR, "dataset_summary.csv"), index=False)
    images.assign(Used=np.where(images["Slice"].fillna(0) == SLICE_USED, "yes", "")).to_csv(
        os.path.join(DATA_DIR, "all_images.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print(summary.to_string(index=False))

    print("\nSplits (people per trial):")
    make_splits(used)
    print("\nCopying the pictures used:")
    copy_used_pictures(used)
    print("\nPicture of one person:")
    one_person_figure(images)
    print("\nDone! Next: python code/KAGGLE/step2_train_and_test.py")


if __name__ == "__main__":
    main()
