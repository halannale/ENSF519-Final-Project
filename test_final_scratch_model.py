import src.ensf519_final_project as project

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
import random
from PIL import Image
import os

DATA_DIR = "./data/asl_alphabet"
SEED = 519

FINAL_LR = 1e-3 # based on training experiments
FINAL_BATCHSIZE = 32 # based on training experiments
BEST_CHECKPOINT = "output/checkpoints/bs_scratch_cnn_bs32.pt"

def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")

    train_eval_loader = project.get_loader(DATA_DIR, "train", batch_size=FINAL_BATCHSIZE, transform=project.get_eval_transform(128))
    test_loader  = project.get_loader(DATA_DIR, "test",  batch_size=FINAL_BATCHSIZE, transform=project.get_eval_transform(128))

    best_model = project.ScratchCNN().to(DEVICE)
    best_model.load_state_dict(torch.load(BEST_CHECKPOINT, map_location=DEVICE, weights_only=True))

    test_loss, test_accuracy, test_predictions = project.evaluate_cnn(best_model, test_loader, DEVICE)
    print(f"Best Checkpoint: {BEST_CHECKPOINT}")
    print(f"Test Loss:       {test_loss:.4f}")
    print(f"Test Accuracy:   {test_accuracy:.4f}")

    y_true = np.array([int(row["ClassId"]) for row in test_loader.dataset.rows])
    y_pred = test_predictions.numpy()
    labels = list(range(len(project.STATIC_LETTERS)))
    confusion_matrix = metrics.confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(10, 10))
    cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels=project.STATIC_LETTERS)
    ax.set_title("Confusion Matrix for Best Checkpoint")
    cm_display.plot(ax=ax)
    plt.savefig("results/scratch_cnn_confusion_matrix.png")
    plt.show()

    fig, axes = plt.subplots(1, 10, figsize=(14, 2))
    rng = random.Random(SEED)
    indices = rng.sample(range(len(y_true)), 10)

    for i in range(10):
        idx = indices[i]
        row = test_loader.dataset.rows[idx]
        img = Image.open(os.path.join(DATA_DIR, row["Path"]))
        true_lbl = project.STATIC_LETTERS[y_true[idx]]
        pred_lbl = project.STATIC_LETTERS[y_pred[idx]]

        axes[i].imshow(img)
        axes[i].set_title(f"{true_lbl} / {pred_lbl}")

    plt.tight_layout()
    plt.savefig("results/scratch_cnn_samples.png")
    plt.show()

if __name__ == "__main__":
    main()