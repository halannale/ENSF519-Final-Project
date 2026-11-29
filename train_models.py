import src.ensf519_final_project as project

import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

DATA_DIR = "./data/asl_alphabet"

def main():
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")

    train_loader = project.get_loader(DATA_DIR, "train", 64, project.get_train_transform(128))
    val_loader   = project.get_loader(DATA_DIR, "val",   batch_size=64, transform=project.get_eval_transform(128))
    test_loader  = project.get_loader(DATA_DIR, "test",  batch_size=64, transform=project.get_eval_transform(128))

    baseline_model = project.ScratchCNN().to(DEVICE)
    lr = 1e-3
    weight_decay = 0.0
    baseline_history = project.train_or_load("baseline_scratch_cnn", baseline_model, train_loader, DEVICE, num_epochs=4, lr=lr, weight_decay=weight_decay)
    baseline_val_losses, baseline_val_accuracy, baseline_predictions = project.evaluate(baseline_model, val_loader, DEVICE)

    print(f"Validation loss: {baseline_val_losses:.4f}")
    print(f"Validation accuracy: {baseline_val_accuracy:.4f}")

if __name__ == "__main__":
    main()