"""Training and evaluation"""

import torch
from torch.nn import functional as F
import os

CHECKPOINT_DIR = "checkpoints"

def train_or_load(name, model, train_loader, device, num_epochs=15, **train_kwargs):
    """Train the model, and saving it or load existing checkpoint."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    model_path = os.path.join(CHECKPOINT_DIR, f"{name}.pt")
    history_path = os.path.join(CHECKPOINT_DIR, f"{name}_history.pt")

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = torch.load(history_path)
        print(f"Loaded {model_path}")
    else:
        history = train_model(model, train_loader, num_epochs, device, **train_kwargs)
        torch.save(model.state_dict(), model_path)
        torch.save(history, history_path)

    return history

@torch.no_grad()
def evaluate(model, loader, device):
    """Classify all images of loader, and return the accuracy and the predictions.

    args:
        model: a module that maps a batch of images to logits
        loader: a DataLoader that returns batches (images, labels)
        device: the device of the model
    outputs:
        accuracy: float, the fraction of correctly classified images
        predictions: shape (num_images,), torch.long, on the CPU, the predicted
            classes in the order of the loader
    """
    accuracy, predictions = None, []
    model.eval()
    image_num = 0
    correct = 0
    total_loss = 0.0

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

def train_model(model, train_loader, num_epochs, device, lr, weight_decay):
    """Train the parameters of the model that require gradients with the cross-entropy loss.

    args:
        model: a module that maps a batch of images to logits of shape (batch_size, C)
        train_loader: a DataLoader that returns batches (images, labels)
        num_epochs: the number of epochs to train
        device: the device of the model
        lr: the learning rate of AdamW
        weight_decay: the weight decay of AdamW
    outputs:
        history: list of floats, the training loss of every mini-batch
    """

    history = []
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    adam_optimizer = torch.optim.AdamW(trainable_parameters, lr=lr, weight_decay=weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        adam_optimizer, 
        T_max=num_epochs * len(train_loader),
    )
    
    model.train()
    for epoch in range(num_epochs):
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
            history.append(train_loss.item())
    return history