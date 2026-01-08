# src/hsf/attacks/grad_poison.py

from typing import Optional, Dict, Any, Callable
import torch.nn as nn


def make_sign_flip_attack(scale: float = 1.0, layer_prefix: Optional[str] = None):
    """
    简单梯度中毒：按符号翻转梯度并放大 scale 倍。
    layer_prefix 可选：只对名字以该前缀开头的参数生效。
    """

    def attack(model: nn.Module):
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            if layer_prefix is not None and not name.startswith(layer_prefix):
                continue
            p.grad.mul_(-float(scale))

    return attack


def build_grad_attack_from_config(cfg: Dict[str, Any]) -> Callable[[nn.Module], None]:
    atk_type = cfg.get("type", "")
    if atk_type == "grad_signflip":
        scale = float(cfg.get("scale", 1.0))
        layer_prefix = cfg.get("layer_prefix", None)
        return make_sign_flip_attack(scale=scale, layer_prefix=layer_prefix)

    raise ValueError(f"Unsupported grad attack type: {atk_type}")
