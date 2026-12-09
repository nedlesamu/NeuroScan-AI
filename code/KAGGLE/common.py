"""
NeuroScan AI - Shared Settings and CSV Format
=============================================
Everything the step scripts share: folder paths, data and training settings,
class numbering, and the teacher-required trial CSV format (data rows, then the
confusion matrix, per-category TP/FP/FN/TN, split, metrics and picture-list
blocks at the bottom).

All paths are relative to the project folder, so the project works from any
location without editing.
"""

import io
import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = os.path.join(PROJECT_DIR, "SAMPLE", "KAGGLE", "OriginalDataset")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results", "KAGGLE")                  # the workbook
DATA_DIR = os.path.join(PROJECT_DIR, "SAMPLE", "KAGGLE", "dataset")       # counts, list of all images, one-person picture
SPLITS_DIR = os.path.join(PROJECT_DIR, "SAMPLE", "KAGGLE", "splits")      # which images are training / test in each trial
RUNS_DIR = os.path.join(PROJECT_DIR, "SAMPLE", "KAGGLE", "runs")       # answers, graphs and summary the workbook is made from
TRIALS_DIR = os.path.join(RUNS_DIR, "trials")      # one teacher-format CSV per trial
GRAPHS_DIR = os.path.join(RUNS_DIR, "graphs")
CHECKPOINTS_DIR = os.path.join(PROJECT_DIR, "checkpoints", "KAGGLE", "4_stages_slice29")

# ---------------------------------------------------------------------------
# Data: one image per person, people split 80/20 within each category
# ---------------------------------------------------------------------------
CATEGORIES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]   # folders = classes 1-4
SLICE_USED = 29        # one image per person: slice 29 (every person has slices 27-32)
TEST_FRACTION = 0.2    # share of each category's people used for testing (at least 1 person)

# Role of each used picture in a trial ("Role" column of SAMPLE/KAGGLE/splits/trial_N_split.csv)
ROLE_TEST = "test"
ROLE_TRAIN = "training"

# ---------------------------------------------------------------------------
# Training settings
# ---------------------------------------------------------------------------
NUM_TRIALS = 7
RANDOM_SEED_BASE = 42           # Seeds: 42, 84, 126, 168, 210, 252, 294 (trial x 42)
BATCH_SIZE = 32
LEARNING_RATE = 1e-4            # Adam, kept constant
EPOCHS = 4                      # fixed number of training epochs, the same in all 7 trials (no validation people)
IMAGE_SIZE = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# No augmentation: training and test images are prepared the same way (resized, then normalized)

# ---------------------------------------------------------------------------
# Class numbering (1 = healthiest, 4 = most severe)
# ---------------------------------------------------------------------------
CLASS_TO_NUM = {
    "NonDemented - Control V": 1,
    "VeryMildDemented": 2,
    "MildDemented": 3,
    "ModerateDemented": 4
}
NUM_TO_NAME = {v: k for k, v in CLASS_TO_NUM.items()}
SHORT_NAME = {1: "NonDemented", 2: "VeryMildDemented", 3: "MildDemented", 4: "ModerateDemented"}

# Model output index -> class text (alphabetical folder order, as in the original project)
MODEL_CLASSES = ["MildDemented", "ModerateDemented", "NonDemented - Control V", "VeryMildDemented"]
FOLDER_TO_INDEX = {"MildDemented": 0, "ModerateDemented": 1, "NonDemented": 2, "VeryMildDemented": 3}

COLUMN_ORDER = [
    "#", "Actual", "Actual #",
    "P_Value_NonDemented___Control_V_1", "P_Value_VeryMildDemented_2",
    "P_Value_MildDemented_3", "P_Value_ModerateDemented_4",
    "Predicted", "Predicted #", "Confidence", "Correct",
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def confusion_counts(df, cat):
    """One-vs-all TP, FP, FN, TN for category cat (1-4)."""
    tp = int(((df["Predicted #"] == cat) & (df["Actual #"] == cat)).sum())
    fp = int((df["Predicted #"] == cat).sum()) - tp
    fn = int((df["Actual #"] == cat).sum()) - tp
    tn = len(df) - tp - fp - fn
    return tp, fp, fn, tn


def compute_all_metrics(tp, fp, fn, tn):
    """The 5 one-vs-all statistics kept in the trial CSV (one category against the other three)."""
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0          # recall: share of this category's test pictures found
    specificity = tn / (tn + fp) if (tn + fp) else 0.0          # share of the other test pictures not called this
    precision = tp / (tp + fp) if (tp + fp) else 0.0            # share of this answer that was right
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if (precision + sensitivity) else 0.0)
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0       # -1 to 1; 0 = no better than chance
    return {"sensitivity": sensitivity, "specificity": specificity, "precision": precision, "f1": f1, "mcc": mcc}


def trial_summary(df):
    """Overall (multi-class) numbers for one trial's data rows."""
    out = {"Test_Images": len(df), "Accuracy": df["Correct"].mean()}
    f1s, recalls = [], []
    for cat in [1, 2, 3, 4]:
        m = compute_all_metrics(*confusion_counts(df, cat))
        f1s.append(m["f1"])
        recalls.append(m["sensitivity"])
        out[f"Recall_{SHORT_NAME[cat]}"] = m["sensitivity"]
    out["Macro_F1"] = float(np.mean(f1s))
    out["Balanced_Accuracy"] = float(np.mean(recalls))
    wrong = df[df["Correct"] == 0]
    confidence = wrong["Confidence"].str.rstrip("%").astype(float)
    out["Errors_Off_By_One_Level"] = (
        float(((wrong["Predicted #"] - wrong["Actual #"]).abs() == 1).mean()) if len(wrong) else float("nan"))
    out["Errors_With_Over_90pct_Confidence"] = float((confidence > 90).mean()) if len(wrong) else float("nan")
    return out


# ---------------------------------------------------------------------------
# Trial CSV format
# ---------------------------------------------------------------------------
def make_row(row_index, true_label_idx, outputs):
    """Build one CSV row from a single image's raw model output (4 logits, 1-D tensor)."""
    import torch                        # imported here, so the report step never loads PyTorch
    import torch.nn.functional as F
    probs = F.softmax(outputs, dim=0)
    conf_value, pred = torch.max(probs, 0)

    actual_text = MODEL_CLASSES[true_label_idx]
    predicted_text = MODEL_CLASSES[pred.item()]
    confidence = conf_value.item() * 100.0

    # P_Value columns: raw logits min-max normalized per image to 0-1.
    # (value - min) / (max - min): keeps the ordering, no negatives, doesn't sum to 1.
    # These are model scores, NOT statistical p-values.
    # Model output order: [MildDemented, ModerateDemented, NonDemented - Control V, VeryMildDemented]
    raw_logits = outputs.cpu().numpy()
    logit_min = raw_logits.min()
    logit_max = raw_logits.max()
    if logit_max > logit_min:
        normalized = (raw_logits - logit_min) / (logit_max - logit_min)
    else:
        normalized = np.zeros_like(raw_logits)

    return {
        "#": f"{row_index + 1:02d}",                                       # zero-padded row number
        "Actual": actual_text,
        "Actual #": CLASS_TO_NUM[actual_text],
        "P_Value_NonDemented___Control_V_1": float(normalized[2]),  # NonDemented is index 2 (severity 1)
        "P_Value_VeryMildDemented_2": float(normalized[3]),        # VeryMildDemented is index 3 (severity 2)
        "P_Value_MildDemented_3": float(normalized[0]),             # MildDemented is index 0 (severity 3)
        "P_Value_ModerateDemented_4": float(normalized[1]),         # ModerateDemented is index 1 (severity 4)
        "Predicted": predicted_text,
        "Predicted #": CLASS_TO_NUM[predicted_text],
        "Confidence": f"{confidence:.2f}%",
        "Correct": 1 if actual_text == predicted_text else 0,
    }


def split_block(pictures, df):
    """Exact picture counts of one trial, per category and in total (written under the confusion summary):
    how many pictures there are, how many were for training and testing, and how many test pictures the
    model predicted correctly."""
    role = pictures["Role"]
    in_dataset = {c: len(os.listdir(os.path.join(DATASET_DIR, c))) for c in CATEGORIES}

    def column(name, is_cat, in_cat, actual):
        used = int(is_cat.sum())
        test = int((is_cat & (role == ROLE_TEST)).sum())
        right = int(df.loc[actual, "Correct"].sum())
        return [name, in_cat, in_cat - used, used, int((is_cat & (role != ROLE_TEST)).sum()),
                test, right, test - right, f"{right / test:.2%}"]

    data = {"Split": ["", "Pictures in the dataset", "Pictures not used",
                      "Pictures used", "Training pictures", "Test pictures",
                      "Test pictures predicted correctly", "Test pictures predicted incorrectly",
                      "Share of test pictures predicted correctly"]}
    for cat, folder in enumerate(CATEGORIES, start=1):
        data[f"Data {cat}"] = column(NUM_TO_NAME[cat], pictures["Category"] == folder, in_dataset[folder],
                                     df["Actual #"] == cat)
    data["Total"] = column("All categories", role.notna(), sum(in_dataset.values()), df["Actual #"] > 0)
    return pd.DataFrame(data)


def picture_list(pictures, df):
    """Every picture of one trial: the test pictures numbered like the data rows, then the training pictures."""
    test = pictures[pictures["Role"] == ROLE_TEST]
    assert len(test) == len(df) and (test["Category"].map(CATEGORIES.index).to_numpy() + 1
                                     == df["Actual #"].to_numpy()).all(), "test pictures don't match the rows"
    listing = pd.concat([test.assign(**{"#": [f"{i + 1:02d}" for i in range(len(test))]}),
                         pictures[pictures["Role"] != ROLE_TEST].assign(**{"#": ""})])
    return listing[["#", "Category", "Person", "File", "Role"]]


def confusion_matrix_block(df):
    """4 x 4 table of the test pictures: one row per actual category, one column per predicted category.
    Every test picture is in exactly one cell, so the whole table adds up to the number of test pictures.
    The diagonal (actual = predicted) holds the correct answers (the TP of each category)."""
    counts = np.zeros((4, 4), dtype=int)
    np.add.at(counts, (df["Actual #"].to_numpy() - 1, df["Predicted #"].to_numpy() - 1), 1)
    data = {"Confusion matrix": ["(rows = actual, columns = predicted)",
                                 *[f"Actual: {NUM_TO_NAME[cat]}" for cat in [1, 2, 3, 4]],
                                 "Total predicted"]}
    for cat in [1, 2, 3, 4]:
        data[f"Predicted {cat}"] = [NUM_TO_NAME[cat], *counts[:, cat - 1], counts[:, cat - 1].sum()]
    data["Total"] = ["Actual total", *counts.sum(axis=1), counts.sum()]
    return pd.DataFrame(data)


def summary_blocks(df, pictures=None):
    """The blocks written under the data rows of a trial CSV, in order:
    confusion matrix, per-category TP/FP/FN/TN, split, statistics, picture list."""
    # --- Per category: that category against the other three (one-vs-all) ---
    # Each COLUMN counts every test picture once: TP + FP + FN + TN = all test pictures (the sum row shows it).
    # "Total predicted" (= TP + FP) is kept apart, below a blank row, because it is not part of that sum.
    chart_data = {"Metric": ["(each column = that category against the other three)",
                             "Correctly predicted as this category (TP)", "Wrongly predicted as this category (FP)",
                             "This category, predicted as another (FN)", "Not this category, not predicted as it (TN)",
                             "TP + FP + FN + TN", "", "Total predicted as this category (TP + FP)"]}
    for cat in [1, 2, 3, 4]:
        tp, fp, fn, tn = confusion_counts(df, cat)
        chart_data[f"Data {cat}"] = [NUM_TO_NAME[cat], tp, fp, fn, tn, tp + fp + fn + tn, "", tp + fp]
    chart = pd.DataFrame(chart_data)

    # --- Classification metrics, one-vs-all per category ---
    metrics_data = {"Metric": ["", "Sensitivity (TPR/Recall)", "Specificity (TNR)", "Precision (PPV)",
                               "F1 Score", "MCC"]}
    for cat in [1, 2, 3, 4]:
        m = compute_all_metrics(*confusion_counts(df, cat))
        metrics_data[f"Data {cat}"] = [NUM_TO_NAME[cat], m["sensitivity"], m["specificity"],
                                       m["precision"], m["f1"], m["mcc"]]
    metrics = pd.DataFrame(metrics_data)

    split = listing = None
    if pictures is not None:
        listing = picture_list(pictures, df)            # also checks the test pictures line up with the rows
        split = split_block(pictures, df)
    return [b for b in (confusion_matrix_block(df), chart, split, metrics, listing) if b is not None]


def write_trial_csv(rows, csv_path, pictures=None):
    """Write the data rows plus the summary blocks (see summary_blocks) to one CSV.
    pictures: the trial's 200 pictures (Category, Person, File, Role), test pictures first and in the
    same order as rows."""
    df = pd.DataFrame(rows, columns=COLUMN_ORDER)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        df.to_csv(f, index=False)
        for block in summary_blocks(df, pictures):
            f.write(chr(10))        # blank separator row
            block.to_csv(f, index=False)

    print(f"  Saved: {csv_path} ({len(df)} rows)")
    print(f"  Accuracy: {df['Correct'].mean():.2%}")
    return df


def read_trial_csv(csv_path):
    """Read only the per-image data rows (above the first blank line) of a trial CSV."""
    with open(csv_path) as f:
        data_block = f.read().split("\n\n")[0]
    return pd.read_csv(io.StringIO(data_block), dtype={"#": str})
