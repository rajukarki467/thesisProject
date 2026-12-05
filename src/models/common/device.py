"""Device selection utilities for automatic GPU/CPU execution."""

import torch


def get_default_device() -> str:
    """Return 'cuda' when a CUDA GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_device(device: str | torch.device | None = None) -> str:
    """Resolve a target compute device string ('cuda' if available, else 'cpu')."""
    if device is None:
        return get_default_device()

    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return str(device)

    normalized = str(device).strip()
    lower = normalized.lower()

    if lower in ("", "auto"):
        return get_default_device()

    if lower.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return normalized

    if lower == "cpu":
        return "cpu"

    raise ValueError(f"Unsupported device: {device}")
