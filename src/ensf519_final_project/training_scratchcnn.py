"""Training and evaluation"""

import copy
import torch
from torch.nn import functional as F
import os

CHECKPOINT_DIR = "output/scratchcnn"

def train_or_load_cnn(name, model, train_loader, device, num_epochs=15, val_loader=None, **train_kwargs):
    """Train the model, and save it or load an existing checkpoint."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    model_path = os.path.join(CHECKPOINT_DIR, f"{name}.pt")
    history_path = os.path.join(CHECKPOINT_DIR, f"{name}_history.pt")

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = torch.load(history_path)
        # convert old checkpoint store history to the new dict format to keep old files usable
        if isinstance(history, list):
            history = {"train_loss": history, "val_loss": [], "val_accuracy": [], "best_epoch": None}
        print(f"Loaded {model_path}")
    else:
        history = train_cnn_model(model, train_loader, num_epochs, device, val_loader=val_loader, **train_kwargs)
        torch.save(model.state_dict(), model_path)
        torch.save(history, history_path)

    return history

@torch.no_grad()
def evaluate_cnn(model, loader, device):
    """Classify all images of loader, and return the total loss, accuracy and the predictions.

    args:
        model: a module that maps a batch of images to logits
        loader: a DataLoader that returns batches (images, labels)
        device: the device of the model
    outputs:
        total_loss: float, the mean cross-entropy loss per image   
        accuracy: float, the fraction of correctly classified images
        predictions: shape (num_images,), torch.long, on the CPU, the predicted
            classes in the order of the loader
    """
    print("Starting evaluate...")

    accuracy, predictions = None, []
    total_loss = 0.0
    model.eval()
    image_num = 0
    correct = 0

    for image,label in loader:
        image = image.to(device)
        label = label.to(device)

        # forward pass
        logits = model(image)

        # select class with highest logit
        prediction = logits.argmax(dim=1)
        predictions.append(prediction.cpu())
        total_loss += F.cross_entropy(logits, label, reduction="sum").item()

        # see if it's correct
        correct += (prediction == label).sum().item()

        image_num += prediction.size(0)

    total_loss = float(total_loss / image_num)
    predictions = torch.cat(predictions)
    accuracy = float(correct / image_num)
    return total_loss, accuracy, predictions

def train_cnn_model(model, train_loader, num_epochs, device, lr, weight_decay, val_loader=None):
    """Train the parameters of the model that require gradients with the cross-entropy loss.

    args:
        model: a module that maps a batch of images to logits of shape (batch_size, C)
        train_loader: a DataLoader that returns batches (images, labels)
        num_epochs: the number of epochs to train
        device: the device of the model
        lr: the learning rate of AdamW
        weight_decay: the weight decay of AdamW
        val_loader: optional DataLoader for the validation split. If given, the model is
            validated after every epoch and the weights with the best validation
            accuracy are restored into the model at the end.
    outputs:
        history: dict with
            "train_loss": list of floats, the training loss of every mini-batch
            "val_loss": list of floats, the validation loss after every epoch
            "val_accuracy": list of floats, the validation accuracy after every epoch
            "best_epoch": int, the epoch (1-indexed) of the kept weights, or None without val_loader
    """

    print("Starting train_model...")

    # history is a dict so it can hold per-batch and per-epoch values
    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "best_epoch": None}
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    adam_optimizer = torch.optim.AdamW(trainable_parameters, lr=lr, weight_decay=weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        adam_optimizer, 
        T_max=num_epochs * len(train_loader),
    )

    # this will track the best validation results seen so far for checkpoint selection
    best_accuracy, best_loss, best_state = -1.0, float("inf"), None

    # loop over epochs, and within each epoch loop over mini-batches
    for epoch in range(num_epochs):
        model.train()
        for x,y in train_loader:
            x = x.to(device)
            y = y.to(device)
        
            # forward pass
            logits = model(x)
        
            # calculate losses
            train_loss = F.cross_entropy(logits, y)
        
            # back propogation
            adam_optimizer.zero_grad()
            train_loss.backward()
            adam_optimizer.step()
            lr_scheduler.step()
        
            # update loss_history
            history["train_loss"].append(train_loss.item())

        # validate after every epoch and keep the best weights
        if val_loader is not None:
            val_loss, val_accuracy, _ = evaluate(model, val_loader, device)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

            # best = higher val accuracy, where ties are broken by lower val loss
            if val_accuracy > best_accuracy or (val_accuracy == best_accuracy and val_loss < best_loss):
                best_accuracy, best_loss = val_accuracy, val_loss
                best_state = copy.deepcopy(model.state_dict())
                history["best_epoch"] = epoch + 1

            print(f"Epoch {epoch + 1}/{num_epochs}: "
                  f"train loss {sum(history['train_loss'][-len(train_loader):]) / len(train_loader):.4f}, "
                  f"val loss {val_loss:.4f}, val acc {val_accuracy:.4f}"
                  f"{' (best)' if history['best_epoch'] == epoch + 1 else ''}")

    # restore the best weights, so the model returned is the selected checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    return history