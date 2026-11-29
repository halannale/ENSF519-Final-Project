import src.ensf519_final_project as project
import os
from PIL import Image
import matplotlib.pyplot as plt
import torch

DATA_DIR = "./data/asl_alphabet"

def main():
    # check if the dataset exists, download it if it doesn't
    # the download_asl_dataset was changed to create train_all.csv and test_official.csv instead of train_all.csv and test.csv
    if not os.path.exists(os.path.join(DATA_DIR, "train_all.csv")):
        project.download_asl_dataset(DATA_DIR)

    print("Dataset ready at:", DATA_DIR)

    # split train_all.csv into train/test/val (70/15/15) by adjacent blocks if val.csv is missing
    if not os.path.exists(os.path.join(DATA_DIR, "val.csv")):
        project.split_dataset(DATA_DIR)
    print("Done")

    # check the splits: sizes, class counts, and no block shared between splits
    splits = {s: project.read_rows(os.path.join(DATA_DIR, f"{s}.csv")) for s in ["train", "val", "test"]}
    blocks = {s: {project.block_of(r) for r in rs} for s, rs in splits.items()}

    for s, rs in splits.items():
        print(f"{s}: {len(rs):,} images, {len({r['ClassId'] for r in rs})} classes")

    assert not blocks["train"] & blocks["val"], "train/val share blocks"
    assert not blocks["train"] & blocks["test"], "train/test share blocks"
    assert not blocks["val"] & blocks["test"], "val/test share blocks"
    print("No overlap between splits")

    # check the transforms and loaders: batch shapes, normalization, and model output
    train_loader = project.get_loader(DATA_DIR, "train", 64, project.get_train_transform(128))
    val_loader = project.get_loader(DATA_DIR, "val", 64, project.get_eval_transform(128))

    for name, loader in [("train", train_loader), ("val", val_loader)]:
        images, labels = next(iter(loader))
        print(f"{name}: images {tuple(images.shape)}, labels {tuple(labels.shape)}, dtype {images.dtype}")
        print(f"  mean: {images.mean().item():.3f}, std: {images.std().item():.3f}, "
              f"min/max: {images.min().item():.2f}/{images.max().item():.2f}")

    model = project.ScratchCNN()
    print("Model output shape:", tuple(model(images).shape))  # expect (64, 24)

    # check that the initial loss is as expected before training
    model.eval()

    with torch.no_grad():
        images, labels = next(iter(train_loader))
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        init_loss = F.cross_entropy(logits, labels).item()
    
    print(f"Initial loss: {init_loss:.4f}") # expect -ln(1/C) = -ln(1/24) = 3.1781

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

if __name__ == "__main__":
    main()