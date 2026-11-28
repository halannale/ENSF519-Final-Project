import src.ensf519_final_project as project
import os
from PIL import Image
import matplotlib.pyplot as plt

DATA_DIR = "./data/asl_alphabet"

# check if the dataset exists, download it if it doesn't
if not os.path.exists(os.path.join(DATA_DIR, "test.csv")):
    project.download_asl_dataset(DATA_DIR)

print("Dataset ready at:", DATA_DIR)

# check if validation split exists, split dataset if it doesn't
if not os.path.exists(os.path.join(DATA_DIR, "val.csv")):
    project.split_dataset(DATA_DIR)
print("Done")

# check that the splits are correct
# train_rows = project.read_rows(os.path.join(DATA_DIR, "train.csv"))
# val_rows = project.read_rows(os.path.join(DATA_DIR, "val.csv"))

# train_all_rows = project.read_rows(os.path.join(DATA_DIR, "train_all.csv"))
# train_tracks = {project.block_of(row) for row in train_rows}
# val_tracks = {project.block_of(row) for row in val_rows}
# for split, rows, tracks in [("train", train_rows, train_tracks), ("val", val_rows, val_tracks)]:
#     num_classes = len({row["ClassId"] for row in rows})
#     print(f"{split}: {len(rows):,} images ({len(rows) / len(train_all_rows):.1%}), "
#           f"{len(tracks)} tracks, {num_classes} classes")
# print("Tracks in both sets:", len(train_tracks & val_tracks))

# Check ASLDataset on the validation set, without a transform
# dataset = project.ASLDataset(DATA_DIR, "val")
# print("Validation images:", len(dataset))
# assert len(dataset) == len(val_rows), "len(dataset) should be the number of rows in val.csv"

# image, label = dataset[0]
# print("First image:", image, "label:", label)
# assert isinstance(image, Image.Image) and image.mode == "RGB", "without a transform, the image should be an RGB PIL image"
# assert isinstance(label, int) and label == int(val_rows[0]["ClassId"]), "label should be the ClassId of the row, as an int"
# print("ASLDataset passed the check")

# show some images
# letter_O = [row for row in train_all_rows if row["ClassName"] == "O" and project.block_of(row, block_size=150)[1] == 0]

# fig, axes = plt.subplots(1, 10, figsize=(14, 2))
# for ax, row in zip(axes, letter_O[::3]):
#     image = Image.open(os.path.join(DATA_DIR, row["Path"]))
#     ax.imshow(image)
#     ax.set_title(f"{image.width} x {image.height}", fontsize=8)
#     ax.axis("off")
# plt.show()