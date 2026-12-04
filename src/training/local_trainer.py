## Local Client steup 

import copy
import time

import torch
import torch.nn as nn

try:
    import psutil
    PROCESS = psutil.Process()
except ImportError:
    psutil = None
    PROCESS = None


def train_local_model(
    global_model,
    train_loader,
    learning_rate=0.001,
    local_epochs=3,
    optimizer_name="adam",
    weight_decay=0.0001,
    device="cpu"
):

    model = copy.deepcopy(global_model)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    if optimizer_name.lower() == "adam":

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    elif optimizer_name.lower() == "sgd":

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    else:

        raise ValueError(
            f"Unsupported optimizer: {optimizer_name}"
        )

    start_time = time.perf_counter()

    epoch_losses = []
    epoch_accuracies = []

    model.train()

    for epoch in range(local_epochs):

        total_loss = 0.0
        correct = 0
        total = 0

        for X, y in train_loader:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = model(X)

            loss = criterion(outputs, y)

            loss.backward()

            optimizer.step()

            batch_size = y.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == y
            ).sum().item()

            total += batch_size

        epoch_losses.append(
            total_loss / total
        )

        epoch_accuracies.append(
            correct / total
        )

    training_time = time.perf_counter() - start_time

    cpu_usage = None
    memory_usage = None

    if PROCESS is not None:

        cpu_usage = PROCESS.cpu_percent(interval=None)

        memory_usage = (
            PROCESS.memory_info().rss / (1024 ** 2)
        )

    return {
        "state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },

        "num_samples": len(train_loader.dataset),

        "train_loss": epoch_losses[-1],

        "train_accuracy": epoch_accuracies[-1],

        "training_time_seconds": training_time,

        "cpu_usage": cpu_usage,

        "memory_usage_mb": memory_usage,

        "epoch_losses": epoch_losses,

        "epoch_accuracies": epoch_accuracies
    }
