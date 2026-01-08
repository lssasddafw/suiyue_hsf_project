# src/hsf/federated/utils.py

from typing import List, Tuple
import copy

import torch
import torch.nn as nn


def get_model_param_shapes(model: nn.Module) -> List[torch.Size]:
    return [p.data.shape for p in model.parameters()]


def flatten_model_params(model: nn.Module) -> torch.Tensor:
    """
    把当前模型参数展成一个 1D tensor（float32, 在 CPU 上）。
    """
    vecs = []
    for p in model.parameters():
        vecs.append(p.data.detach().cpu().view(-1))
    return torch.cat(vecs, dim=0)


def unflatten_to_model(
    model: nn.Module,
    vec: torch.Tensor,
) -> None:
    """
    将一个展平向量按模型参数形状拷回 model.data。
    """
    vec = vec.detach().cpu()
    offset = 0
    for p in model.parameters():
        numel = p.data.numel()
        slice_flat = vec[offset : offset + numel]
        slice_view = slice_flat.view_as(p.data)
        p.data.copy_(slice_view.to(p.data.device, dtype=p.data.dtype))
        offset += numel


def get_delta_vector(
    global_model: nn.Module,
    client_model: nn.Module,
) -> torch.Tensor:
    """
    计算 client_model 与 global_model 的参数差（client - global）的展平向量。
    """
    g_vec = flatten_model_params(global_model)
    c_vec = flatten_model_params(client_model)
    return c_vec - g_vec


def apply_delta_vector(
    model: nn.Module,
    delta_vec: torch.Tensor,
    scale: float = 1.0,
) -> None:
    """
    把展平的 delta 向量加到 model 参数上： w <- w + scale * delta。
    """
    delta_vec = (scale * delta_vec).detach().cpu()
    offset = 0
    for p in model.parameters():
        numel = p.data.numel()
        slice_flat = delta_vec[offset : offset + numel]
        slice_view = slice_flat.view_as(p.data)
        p.data.add_(slice_view.to(p.data.device, dtype=p.data.dtype))
        offset += numel


def clone_model(model: nn.Module) -> nn.Module:
    """
    深拷贝模型结构和参数。
    """
    return copy.deepcopy(model)
