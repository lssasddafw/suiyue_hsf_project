
from typing import Tuple
import torch


def add_trigger(
    images: torch.Tensor,
    pattern: str = "corner",
    size: int = 4,
    value: float = 1.0,
) -> torch.Tensor:
    x = images.clone()
    b, c, h, w = x.shape
    if pattern == "corner":
        x[:, :, h - size : h, w - size : w] = value
    else:
        x[:, :, :size, :size] = value
    return x


def poison_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    poison_ratio: float,
    target_label: int,
    pattern: str = "corner",
    size: int = 4,
    value: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b = images.size(0)
    num_poison = int(b * poison_ratio)
    if num_poison <= 0:
        return images, targets
    idx = torch.randperm(b)[:num_poison]
    poisoned = add_trigger(images[idx], pattern=pattern, size=size, value=value)
    images = images.clone()
    targets = targets.clone()
    images[idx] = poisoned
    targets[idx] = target_label
    return images, targets
