"""Provided helpers for downloading dataset, and splitting them."""

import kagglehub
import os
import csv
import re
import random


# kaggle asl alphabet dataset
DATASET  = "grassknoted/asl-alphabet"

# classes
STATIC_LETTERS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y",
]

def read_rows(csv_path):
    """Read an image list, and return one dictionary per image."""
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(csv_path, rows):
    """Save a list of rows (dictionaries with the same keys) as a csv file."""
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def _sort_key(filename):
    """Sort filenames like A1.jpg, A2.jpg, ..., A10.jpg in numerical order."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", filename)]

def download_asl_dataset(data_dir):
    """Download Kaggle ASL Alphabet dataset."""

    os.makedirs(data_dir, exist_ok=True)

    # create train_all.csv
    path = kagglehub.dataset_download("grassknoted/asl-alphabet")
    print("Path to dataset files:", path)

    nested_train = os.path.join(path, "asl_alphabet_train", "asl_alphabet_train")
    flat_train = os.path.join(path, "asl_alphabet_train")
    train_dir = nested_train if os.path.exists(nested_train) else flat_train

    train_all_rows = []
    for class_id, letter in enumerate(STATIC_LETTERS):
        class_dir = os.path.join(train_dir, letter)
        filenames = sorted( # ensures the files are sorted in order (will help with data leakage)
            [fn for fn in os.listdir(class_dir) if fn.lower().endswith((".jpg", ".jpeg", ".png"))],
            key=_sort_key,
        )
        for fn in filenames:
            rel_path = os.path.relpath(os.path.join(class_dir, fn), path).replace("\\", "/") # replace so that paths work for windows/macOS/linux
            train_all_rows.append({
                "ClassId": str(class_id),
                "ClassName": letter,
                "Path": rel_path,
            })

    write_rows(os.path.join(data_dir, "train_all.csv"), train_all_rows)

    # create test.csv
    nested_test = os.path.join(path, "asl_alphabet_test", "asl_alphabet_test")
    flat_test = os.path.join(path, "asl_alphabet_test")
    test_dir = nested_test if os.path.exists(nested_test) else flat_test

    if os.path.exists(test_dir):
        letter_to_id = {letter: str(idx) for idx, letter in enumerate(STATIC_LETTERS)}
        test_rows = []
        for fn in sorted(os.listdir(test_dir)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            prefix = fn.split("_")[0].upper()
            if prefix in letter_to_id:
                rel_path = os.path.relpath(os.path.join(test_dir, fn), path).replace("\\", "/") # replace so that paths work for windows/macOS/linux
                test_rows.append({
                    "ClassId": letter_to_id[prefix],
                    "ClassName": prefix,
                    "Path": rel_path,
                })
        if test_rows:
            write_rows(os.path.join(data_dir, "official_test.csv"), test_rows)
    print("Saved to", data_dir)

def block_of(row, block_size=150):
    """Return (ClassId, block number) of an image.

    Groups consecutive burst frames into adjacent blocks so near-identical
    images stay in the same split, prevents data leakage.
    """
    image_name = os.path.splitext(os.path.basename(row["Path"]))[0]  # e.g. "A125"
    image_num = int(image_name[len(row["ClassName"]):])              # e.g. 125
    return row["ClassId"], (image_num - 1) // block_size

def split_dataset(data_dir, val_fraction=0.15, test_fraction=0.15, seed=519):
    """Split train_all.csv into train.csv, val.csv by adjacent blocks.

    Because the Kaggle ASL images are sequential burst frames,
    each class is divided into adjacent blocks before assigning splits so
    near-identical images don't leak between train, val, and test.
    """
    rows = read_rows(os.path.join(data_dir, "train_all.csv"))

    blocks_by_class = {}
    for row in rows:
        class_id, track = block_of(row)
        blocks_by_class.setdefault(class_id, set()).add(track)

    rng = random.Random(seed)
    val_blocks = set()
    for class_id, blocks in blocks_by_class.items():
        num_val = max(1, round(len(blocks) * val_fraction))
        for block in rng.sample(sorted(blocks), num_val):
            val_blocks.add((class_id, block))

    write_rows(os.path.join(data_dir, "train.csv"), [row for row in rows if block_of(row) not in val_blocks])
    write_rows(os.path.join(data_dir, "val.csv"), [row for row in rows if block_of(row) in val_blocks])