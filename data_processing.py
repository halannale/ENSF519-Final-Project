from ensf519_final_project.utils import download_asl_dataset, split_dataset, read_rows, block_of
import os

DATA_DIR = "./data/asl_alphabet"

# check if the dataset exists, download it if it doesn't
if not os.path.exists(os.path.join(DATA_DIR, "test.csv")):
    download_asl_dataset(DATA_DIR)

print("Dataset ready at:", DATA_DIR)

# check if validation split exists, split dataset if it doesn't
if not os.path.exists(os.path.join(DATA_DIR, "val.csv")):
    split_dataset(DATA_DIR)
print("Done")

# check that the splits are correct
train_rows = read_rows(os.path.join(DATA_DIR, "train.csv"))
val_rows = read_rows(os.path.join(DATA_DIR, "val.csv"))

train_all_rows = read_rows(os.path.join(DATA_DIR, "train_all.csv"))
train_tracks = {block_of(row) for row in train_rows}
val_tracks = {block_of(row) for row in val_rows}
for split, rows, tracks in [("train", train_rows, train_tracks), ("val", val_rows, val_tracks)]:
    num_classes = len({row["ClassId"] for row in rows})
    print(f"{split}: {len(rows):,} images ({len(rows) / len(train_all_rows):.1%}), "
          f"{len(tracks)} tracks, {num_classes} classes")
print("Tracks in both sets:", len(train_tracks & val_tracks))