
import torch


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).float().sum().item()
    return correct / float(targets.numel())


def asr(logits: torch.Tensor, targets: torch.Tensor, target_label: int) -> float:
    preds = logits.argmax(dim=1)
    mask = (targets == target_label)
    if mask.sum().item() == 0:
        return 0.0
    success = (preds[mask] == target_label).float().sum().item()
    return success / float(mask.sum().item())
