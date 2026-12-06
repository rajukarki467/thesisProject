"""Local client trainer supporting FedAvg/FedProx and weighted CE or Focal loss."""
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.common.device import resolve_device

try:
    import psutil
    PROCESS = psutil.Process()
except ImportError:
    PROCESS = None


class WeightedFocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class weights (including 0 to ignore a class)."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.weight is not None:
            sample_w = self.weight[targets]
            denom = sample_w.sum()
            if denom <= 0:
                return (focal * 0.0).sum()
            return (focal * sample_w).sum() / denom
        return focal.mean()


class SafeWeightedCrossEntropyLoss(nn.Module):
    """CrossEntropyLoss that safely returns 0 if all samples in a batch have 0 class weight."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            sample_w = self.weight[targets]
            denom = sample_w.sum()
            if denom <= 0:
                return (logits * 0.0).sum()
            ce = F.cross_entropy(
                logits,
                targets,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            return (ce * sample_w).sum() / denom
        return F.cross_entropy(
            logits,
            targets,
            label_smoothing=self.label_smoothing,
        )


def build_criterion(
    loss_type: str = "cross_entropy",
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Create classification loss function (weighted CE or focal loss)."""
    w = class_weights.to(device=device, dtype=torch.float32) if class_weights is not None else None
    normalized = str(loss_type or "cross_entropy").lower()
    if normalized in ("cross_entropy", "ce"):
        return SafeWeightedCrossEntropyLoss(
            weight=w,
            label_smoothing=float(label_smoothing),
        )
    if normalized == "focal":
        return WeightedFocalLoss(
            weight=w,
            gamma=float(focal_gamma),
            label_smoothing=float(label_smoothing),
        )
    raise ValueError(f"Unsupported loss_type: {loss_type}")


def train_local_model(
    global_model,
    train_loader,
    learning_rate=0.001,
    local_epochs=3,
    optimizer_name="adam",
    weight_decay=0.0001,
    device="auto",
    proximal_mu=0.0,
    class_weights=None,
    label_smoothing=0.0,
    grad_clip_norm=None,
    loss_type="cross_entropy",
    focal_gamma=2.0,
):
    if proximal_mu < 0:
        raise ValueError("proximal_mu must be non-negative.")
    if local_epochs < 1:
        raise ValueError("local_epochs must be at least 1.")

    device = resolve_device(device)
    model = copy.deepcopy(global_model).to(device)
    # Fixed reference for FedProx proximal term; skipped under FedAvg (proximal_mu == 0).
    global_parameters = (
        {
            name: p.detach().clone().to(device)
            for name, p in global_model.named_parameters()
        }
        if proximal_mu > 0
        else None
    )
    criterion = build_criterion(
        loss_type=loss_type,
        class_weights=class_weights,
        label_smoothing=label_smoothing,
        focal_gamma=focal_gamma,
        device=device,
    )

    if optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    elif optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    start_time = time.perf_counter()
    epoch_losses, epoch_accuracies = [], []
    model.train()

    for _ in range(local_epochs):
        total_loss, correct, total = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            classification_loss = criterion(outputs, y)

            if proximal_mu > 0:
                proximal_penalty = torch.zeros((), device=device)
                for name, parameter in model.named_parameters():
                    proximal_penalty = proximal_penalty + (
                        parameter - global_parameters[name]
                    ).pow(2).sum()
                objective = classification_loss + (
                    proximal_mu / 2.0
                ) * proximal_penalty
            else:
                objective = classification_loss

            objective.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=float(grad_clip_norm),
                )
            optimizer.step()

            n = y.size(0)
            # Record classification loss only, not the proximal penalty, for comparable logs.
            total_loss += classification_loss.item() * n
            correct += (outputs.argmax(dim=1) == y).sum().item()
            total += n

        if total == 0:
            raise ValueError("Client DataLoader contains no samples.")
        epoch_losses.append(total_loss / total)
        epoch_accuracies.append(correct / total)

    elapsed = time.perf_counter() - start_time
    cpu_usage = PROCESS.cpu_percent(interval=None) if PROCESS else None
    memory_mb = PROCESS.memory_info().rss / (1024 ** 2) if PROCESS else None

    return {
        "state_dict": {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        },
        "num_samples": len(train_loader.dataset),
        "train_loss": epoch_losses[-1],
        "train_accuracy": epoch_accuracies[-1],
        "training_time_seconds": elapsed,
        "cpu_usage": cpu_usage,
        "memory_usage_mb": memory_mb,
        "epoch_losses": epoch_losses,
        "epoch_accuracies": epoch_accuracies,
    }
