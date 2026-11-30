import src.ensf519_final_project as project

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

DATA_DIR = "./data/asl_alphabet"
SEED = 519

def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")

    train_loader = project.get_loader(DATA_DIR, "train", 64, project.get_train_transform(128))
    val_loader   = project.get_loader(DATA_DIR, "val",   batch_size=64, transform=project.get_eval_transform(128))
    test_loader  = project.get_loader(DATA_DIR, "test",  batch_size=64, transform=project.get_eval_transform(128))

    # train split with the eval transform (no augmentation), used to measure train accuracy
    train_eval_loader = project.get_loader(DATA_DIR, "train", batch_size=64, transform=project.get_eval_transform(128))

    baseline_model = project.ScratchCNN().to(DEVICE)

    # run this sanity check before train_or_load (a loaded checkpoint is no longer untrained)
    # we expect an untrained 24-class model to have a loss near 3.178
    baseline_model.eval()
    with torch.no_grad():
        images, labels = next(iter(train_loader))
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        init_loss = F.cross_entropy(baseline_model(images), labels).item()
    print(f"Initial loss: {init_loss:.4f} (expect about 3.18)")

    lr = 1e-3
    weight_decay = 0.0
    # pass val_loader so training validates each epoch and keeps the best weights
    baseline_history = project.train_or_load("baseline_scratch_cnn", baseline_model, train_loader, DEVICE, num_epochs=4, val_loader=val_loader, lr=lr, weight_decay=weight_decay)
    baseline_val_losses, baseline_val_accuracy, baseline_predictions = project.evaluate(baseline_model, val_loader, DEVICE)

    print(f"Validation loss: {baseline_val_losses:.4f}")
    print(f"Validation accuracy: {baseline_val_accuracy:.4f}")

    # train accuracy without augmentation, to compare against validation (overfitting check)
    _, baseline_train_accuracy, _ = project.evaluate(baseline_model, train_eval_loader, DEVICE)
    print(f"Train accuracy: {baseline_train_accuracy:.4f}")
    print(f"Train - val accuracy gap: {baseline_train_accuracy - baseline_val_accuracy:+.4f}")

    # training loss curve (history["train_loss"] holds the loss of every mini-batch)
    window = 50
    # history is now a dict, so pull the list out of it
    train_losses = baseline_history["train_loss"] 
    smoothed = [sum(train_losses[i:i + window]) / window
                for i in range(len(train_losses) - window + 1)]
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, alpha=0.3, label="per batch") 
    plt.plot(range(window - 1, len(train_losses)), smoothed, label=f"{window}-batch average") 
    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.title("Baseline ScratchCNN training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("baseline_loss_curve.png", dpi=150)
    plt.show()

    # per-epoch validation curves (only available when val_loader was passed to train_or_load)
    if baseline_history["val_accuracy"]:
        epochs = range(1, len(baseline_history["val_accuracy"]) + 1)
        _ , (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(epochs, baseline_history["val_loss"], marker="o")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Validation loss")
        ax2.plot(epochs, baseline_history["val_accuracy"], marker="o")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Validation accuracy")
        plt.tight_layout()
        plt.savefig("baseline_val_curves.png", dpi=150)
        plt.show()

if __name__ == "__main__":
    main()