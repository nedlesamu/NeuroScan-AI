"""
Step 2 - Train and Test (7 Trials)
==================================
For each trial (seed = trial x 42), using SAMPLE/KAGGLE/splits/trial_N_split.csv
(one image per person, people split 80% training / 20% test):

  1. Train a fresh ResNet-18 (ImageNet weights) on ALL the training people for
     EPOCHS epochs (the same number in every trial). No augmentation: every image
     (training and test) is only resized to 128x128 and normalized.
  2. Test once on the test people (never seen in training) and write the
     teacher-format CSV, with the split counts and the list of the trial's pictures.

Settings: Adam, constant learning rate 1e-4, batch 32, 128x128 images, ImageNet
normalization, class-weighted loss (the categories have very different sizes).

Outputs:
  SAMPLE/KAGGLE/runs/trials/trial_N_mri_results.csv
  checkpoints/KAGGLE/trial_N_model.pth

USAGE:
    python code/KAGGLE/step2_train_and_test.py             # all 7 trials
    python code/KAGGLE/step2_train_and_test.py --trial 3   # one trial
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset

from common import (BATCH_SIZE, CHECKPOINTS_DIR, DATASET_DIR, EPOCHS, FOLDER_TO_INDEX, IMAGE_SIZE, IMAGENET_MEAN,
                    IMAGENET_STD, LEARNING_RATE, NUM_TRIALS, RANDOM_SEED_BASE, ROLE_TEST, ROLE_TRAIN,
                    SPLITS_DIR, TRIALS_DIR, make_row, write_trial_csv)

# No augmentation: training and test images are prepared the same way (resized in load(), then normalized)

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class Images(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def load(rows):
    """Images (resized, in memory) and labels for the rows of a split file."""
    resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    images = [resize(Image.open(os.path.join(DATASET_DIR, r.Category, r.File)).convert("RGB"))
              for r in rows.itertuples()]
    return images, [FOLDER_TO_INDEX[c] for c in rows["Category"]]


def class_weights(labels):
    """Inverse class frequency: weight_c = N / (4 x n_c)."""
    counts = np.bincount(labels, minlength=4)
    return torch.tensor(len(labels) / (4 * np.maximum(counts, 1)), dtype=torch.float32)


def train(images, labels, epochs, seed, device):
    """Train a fresh ResNet-18 for a fixed number of epochs and return it."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 4)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(labels).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(Images(images, labels, TRANSFORM), batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    return model


def run_trial(trial, device):
    seed = trial * RANDOM_SEED_BASE
    split = pd.read_csv(os.path.join(SPLITS_DIR, f"trial_{trial}_split.csv"))
    train_rows, test_rows = split[split["Split"] == "train"], split[split["Split"] == "test"]
    print(f"\n========== TRIAL {trial}/{NUM_TRIALS} (seed {seed}): "
          f"{len(train_rows)} training people, {len(test_rows)} test people, {EPOCHS} epochs ==========")

    pictures = pd.concat([test_rows.assign(Role=ROLE_TEST), train_rows.assign(Role=ROLE_TRAIN)])

    model = train(*load(train_rows), EPOCHS, seed, device)
    model.eval()
    images, labels = load(test_rows)
    rows = []
    with torch.no_grad():
        for image, label in zip(images, labels):
            outputs = model(TRANSFORM(image).unsqueeze(0).to(device)).squeeze(0).cpu()
            rows.append(make_row(len(rows), label, outputs))
    df = write_trial_csv(rows, os.path.join(TRIALS_DIR, f"trial_{trial}_mri_results.csv"), pictures)

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    torch.save({"trial": trial, "seed": seed, "epochs": EPOCHS, "model_state_dict": model.state_dict(),
                "accuracy": df["Correct"].mean() * 100.0},
               os.path.join(CHECKPOINTS_DIR, f"trial_{trial}_model.pth"))


def main():
    parser = argparse.ArgumentParser(description="Train and test the 7 trials")
    parser.add_argument("--trial", type=int, default=None, help="Single trial number (default: all 7)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    trials = [args.trial] if args.trial is not None else range(1, NUM_TRIALS + 1)
    for trial in trials:
        run_trial(trial, device)
    print("\nDone! Next: python code/KAGGLE/step3_report.py")


if __name__ == "__main__":
    main()
