import src.ensf519_final_project as project

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = "./data/asl_alphabet"
SEED = 519
NUM_EPOCHS = 4
BASELINE_LR = 1e-3
BASELINE_BATCHSIZE = 64

def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")

    train_loader = project.get_loader(DATA_DIR, "train", BASELINE_BATCHSIZE, project.get_train_transform(128))
    val_loader   = project.get_loader(DATA_DIR, "val",   batch_size=BASELINE_BATCHSIZE, transform=project.get_eval_transform(128))
    test_loader  = project.get_loader(DATA_DIR, "test",  batch_size=BASELINE_BATCHSIZE, transform=project.get_eval_transform(128))

    # train split with the eval transform (no augmentation), used to measure train accuracy
    train_eval_loader = project.get_loader(DATA_DIR, "train", batch_size=BASELINE_BATCHSIZE, transform=project.get_eval_transform(128))

    baseline_model = project.ScratchCNN().to(DEVICE)

    # run this sanity check before train_or_load (a loaded checkpoint is no longer untrained)
    # we expect an untrained 24-class model to have a loss near 3.178
    baseline_model.eval()
    with torch.no_grad():
        images, labels = next(iter(train_loader))
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        init_loss = F.cross_entropy(baseline_model(images), labels).item()
    print(f"Initial loss: {init_loss:.4f} (expect about 3.18)")

    weight_decay = 0.0
    # pass val_loader so training validates each epoch and keeps the best weights
    baseline_history = project.train_or_load_cnn("baseline_scratch_cnn", baseline_model, train_loader, DEVICE, num_epochs=NUM_EPOCHS, val_loader=val_loader, lr=BASELINE_LR, weight_decay=weight_decay)
    baseline_val_losses, baseline_val_accuracy, baseline_predictions = project.evaluate_cnn(baseline_model, val_loader, DEVICE)

    batches_per_epoch = len(train_loader)
    baseline_epoch_loss = np.array(
        baseline_history["train_loss"]
    ).reshape(NUM_EPOCHS, batches_per_epoch).mean(axis=1)

    print(f"Validation loss: {baseline_val_losses:.4f}")
    print(f"Validation accuracy: {baseline_val_accuracy:.4f}")

    # train accuracy without augmentation, to compare against validation (overfitting check)
    _, baseline_train_accuracy, _ = project.evaluate_cnn(baseline_model, train_eval_loader, DEVICE)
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
    plt.savefig("results/baseline_loss_curve.png", dpi=150)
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
        plt.savefig("results/baseline_val_curves.png", dpi=150)
        plt.show()


    # compare baseline scratchcnn model with different learning rates
    print("Comparing models with different learning rates:")
    lr_models = {
        "model_0.001": baseline_model,
    }

    lr_model_losses = {
        "model_0.001": baseline_epoch_loss,
    }

    lr_model_metrics = {
        "model_0.001": (baseline_val_losses, baseline_val_accuracy, baseline_predictions),
    }

    learning_rates = [1e-4, 1e-5]

    for lr in learning_rates:
        torch.manual_seed(SEED)
        model = project.ScratchCNN().to(DEVICE)
        model_history = project.train_or_load_cnn(f"lr_scratch_cnn_lr{lr}", model, train_loader, DEVICE, num_epochs=NUM_EPOCHS, val_loader=val_loader, lr=lr, weight_decay=weight_decay)
        model_val_losses, model_val_accuracy, model_val_predictions = project.evaluate_cnn(model, val_loader, DEVICE)

        print(f"model_{lr}:")
        print(f"Validation loss:     {model_val_losses:.4f}")
        print(f"Validation accuracy: {model_val_accuracy:.4f}")
        
        batches_per_epoch = len(train_loader)
        model_epoch_loss = np.array(
            model_history["train_loss"]
        ).reshape(NUM_EPOCHS, batches_per_epoch).mean(axis=1)

        lr_models[f"model_{lr}"] = model
        lr_model_losses[f"model_{lr}"] = model_epoch_loss
        lr_model_metrics[f"model_{lr}"] = (model_val_losses, model_val_accuracy, model_val_predictions)

        # free up space
        lr_models[f"model_{lr}"] = model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    for name, (loss, accuracy, predictions) in lr_model_metrics.items():
        print(f"model:{name:10s} loss:{loss:10.4f} accuracy:{accuracy:10.3f}")

    plt.figure(figsize=(8, 4.5))
    for name, losses in lr_model_losses.items():
        plt.plot(losses, label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("Training loss with different learning rates")
    plt.legend()
    plt.savefig("results/lr_training_loss_curves.png")
    plt.show()

    # compare baseline scratchcnn model with different batch sizes
    print("Comparing models with different batch sizes:")
    bs_models = {
        "model_64": baseline_model,
    }

    bs_model_losses = {
        "model_64": baseline_epoch_loss,
    }

    bs_model_metrics = {
        "model_64": (baseline_val_losses, baseline_val_accuracy, baseline_predictions),
    }

    batch_sizes = [32, 128]

    for bs in batch_sizes:
        torch.manual_seed(SEED)
        model = project.ScratchCNN().to(DEVICE)
        bs_train_loader = project.get_loader(DATA_DIR, "train", bs, project.get_train_transform(128))
        bs_val_loader   = project.get_loader(DATA_DIR, "val",   batch_size=bs, transform=project.get_eval_transform(128))
        model_history = project.train_or_load_cnn(f"bs_scratch_cnn_bs{bs}", model, bs_train_loader, DEVICE, num_epochs=NUM_EPOCHS, val_loader=bs_val_loader, lr=BASELINE_LR, weight_decay=weight_decay)
        model_val_losses, model_val_accuracy, model_val_predictions = project.evaluate_cnn(model, bs_val_loader, DEVICE)

        print(f"model_{bs}:")
        print(f"Validation loss:     {model_val_losses:.4f}")
        print(f"Validation accuracy: {model_val_accuracy:.4f}")
        
        batches_per_epoch = len(bs_train_loader)
        model_epoch_loss = np.array(
            model_history["train_loss"]
        ).reshape(NUM_EPOCHS, batches_per_epoch).mean(axis=1)

        bs_models[f"model_{bs}"] = model
        bs_model_losses[f"model_{bs}"] = model_epoch_loss
        bs_model_metrics[f"model_{bs}"] = (model_val_losses, model_val_accuracy, model_val_predictions)

        # free up space
        bs_models[f"model_{bs}"] = model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    for name, (loss, accuracy, predictions) in bs_model_metrics.items():
        print(f"model:{name:10s} loss:{loss:10.4f} accuracy:{accuracy:10.3f}")

    plt.figure(figsize=(8, 4.5))
    for name, losses in bs_model_losses.items():
        plt.plot(losses, label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("Training loss with different batch sizes")
    plt.legend()
    plt.savefig("results/bs_training_loss_curves.png")
    plt.show()

if __name__ == "__main__":
    main()