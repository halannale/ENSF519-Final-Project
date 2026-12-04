import src.ensf519_final_project as project

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
import random
from PIL import Image
import os
from pathlib import Path

DATA_DIR = "./data/asl_alphabet"
SEED = 519

FINAL_LR = 1e-3 # based on training experiments
FINAL_BATCHSIZE = 32 # based on training experiments
BEST_CHECKPOINT = "output/scratchcnn/bs_scratch_cnn_bs32.pt"

def export_scratch_results(
    model,
    history,
    test_loader,
    device,
    *,
    results_dir: str,
    model_label: str,
    batch_size: int,
    lr: float,
    steps_per_epoch: int,
):
    """Write config.json, history.json, test_predictions.json, results.json, curves.png, and confusion_matrix.png."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(project.STATIC_LETTERS)

    # 1. config.json
    project.write_json(
        {
            "model": model_label,
            "batch_size": batch_size,
            "lr": lr,
            "epochs": len(history["val_accuracy"]),
            "image_size_px": 128,
            "seed": SEED,
        },
        out_dir / project.CONFIG_FILE,
    )

    # 2. history.json & curves.png
    val_losses = history.get("val_loss", [])
    val_accs = history.get("val_accuracy", [])
    step_losses = history.get("train_loss", [])
    ep_losses = history.get("epoch_train_loss", [])
    ep_accs = history.get("epoch_train_acc", [])

    records = []
    for i in range(len(val_accs)):
        if i < len(ep_losses):
            t_loss = ep_losses[i]
        elif len(step_losses) >= (i + 1) * steps_per_epoch:
            chunk = step_losses[i * steps_per_epoch : (i + 1) * steps_per_epoch]
            t_loss = sum(chunk) / len(chunk)
        else:
            t_loss = 0.0

        records.append(
            project.EpochRecord(
                epoch=i + 1,
                stage="train",
                train_loss=t_loss,
                train_accuracy_on_augmented=ep_accs[i] if i < len(ep_accs) else 0.0,
                val_loss=val_losses[i],
                val_accuracy=val_accs[i],
                duration_s=0.0,
            )
        )
    project.write_history(records, step_losses, out_dir)
    project.plot_history(records, out_dir / "curves.png", f"{model_label} training curves", [])

    # 3. Evaluate on test set & write test_predictions.json, confusion_matrix.png, and results.json
    test_res = project.evaluate(model, test_loader, device)
    metrics = project.classification_metrics(test_res.labels, test_res.predictions, class_names)
    confused = project.most_confused_pairs(test_res.labels, test_res.predictions, class_names)
    project.write_test_predictions(test_res.labels, test_res.predictions, class_names, out_dir)
    project.plot_confusion_matrix(
        test_res.labels,
        test_res.predictions,
        class_names,
        out_dir / "confusion_matrix.png",
        f"{model_label} test confusion matrix (accuracy {metrics['accuracy']:.3f})",
    )

    best_ep = history.get("best_epoch")
    best_idx = (best_ep - 1) if best_ep else -1
    project.write_json(
        {
            "model": model_label,
            "architecture": "ScratchCNN",
            "total_parameters": project.count_parameters(model),
            "training_minutes": history.get("training_minutes", 0.0),
            "best_epoch": best_ep,
            "best_val_loss": val_losses[best_idx] if val_losses else None,
            "best_val_accuracy": val_accs[best_idx] if val_accs else None,
            "test": {
                "loss": test_res.mean_loss,
                "num_images": len(test_res.labels),
                **metrics,
                "most_confused": confused,
            },
        },
        out_dir / project.RESULTS_FILE,
    )
    print(f"Saved artifacts to {out_dir}")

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

    test_loss, test_accuracy, test_predictions, test_labels = project.evaluate(best_model, test_loader, DEVICE)
    print(f"Best Checkpoint: {BEST_CHECKPOINT}")
    print(f"Test Loss:       {test_loss:.4f}")
    print(f"Test Accuracy:   {test_accuracy:.4f}")

    history = torch.load("output/scratchcnn/bs_scratch_cnn_bs32_history.pt", weights_only=False)
    
    export_scratch_results(best_model, history, test_loader, DEVICE,
        results_dir="results/scratch_cnn_bs32",
        model_label=f"Scratch CNN (lr=1e-3, bs={FINAL_BATCHSIZE})",
        batch_size=FINAL_BATCHSIZE, lr=FINAL_LR,
        steps_per_epoch=len(train_eval_loader),
    )

    y_true = np.array(test_labels)
    y_pred = np.array(test_predictions)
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