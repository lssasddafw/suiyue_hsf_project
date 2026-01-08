# src/hsf/defense/boundary.py

import math
from collections import OrderedDict
from typing import Dict, Iterable, Mapping, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_module_of_param(model: nn.Module, param_full_name: str) -> nn.Module:
    """Given a parameter name like 'layer2.0.downsample.1.weight', return the owning module."""
    module_path = param_full_name.rsplit(".", 1)[0]
    if not module_path or module_path == param_full_name:
        return None
    try:
        return model.get_submodule(module_path)
    except AttributeError:
        return None


def _is_batchnorm_module(m: nn.Module) -> bool:
    return isinstance(m, nn.modules.batchnorm._BatchNorm)


def _flatten_grad(param: nn.Parameter) -> torch.Tensor:
    """Flatten a parameter gradient; return empty tensor if grad is None."""
    if param.grad is None:
        return torch.zeros(0, device=param.device)
    return param.grad.detach().view(-1)


def compute_layer_scores(
    model: nn.Module,
    layer_param_names: Mapping[str, Iterable[str]],
    dataloader,
    device: torch.device,
    lambda_c: float = 1.0,
    max_batches: int = 64,
    exclude_bn: bool = False,
) -> "OrderedDict[str, float]":
    """
    Instability score per layer/block aligned with “Δφ + λ_c Δψ”:
        u_k = Var_b[ mean(g_k(b)^2) ] + lambda_c * Var_b[ max_abs(g_k(b)) ]
    where g_k(b) is the flattened gradient vector for batch b.
    """
    model.eval()

    # Build allow-list of parameters (and audit BN usage) based on module type.
    allowed_params = set()
    bn_params = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        module = _get_module_of_param(model, pname)
        if module is None:
            continue
        is_bn = _is_batchnorm_module(module)
        if exclude_bn and is_bn:
            continue
        allowed_params.add(pname)
        if is_bn:
            bn_params.append(pname)
    print(
        f"[SSP][AUDIT] exclude_bn={exclude_bn}, used_params={len(allowed_params)}, used_bn_params={len(bn_params)}"
    )
    if bn_params:
        print(f"[SSP][AUDIT] example bn params: {bn_params[:6]}")
    else:
        print("[SSP][AUDIT] BN params excluded or none used in scoring.")

    energy_traces: "OrderedDict[str, List[float]]" = OrderedDict((lname, []) for lname in layer_param_names.keys())
    maxabs_traces: "OrderedDict[str, List[float]]" = OrderedDict((lname, []) for lname in layer_param_names.keys())

    for b_idx, (x, y) in enumerate(dataloader):
        if b_idx >= max_batches:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            loss = F.cross_entropy(logits, y)

        loss.backward()

        for lname, param_names in layer_param_names.items():
            layer_energy = 0.0
            layer_count = 0
            layer_maxabs = 0.0
            for pname in param_names:
                if pname not in allowed_params:
                    continue
                param = model.get_parameter(pname)
                g_flat = _flatten_grad(param)
                if g_flat.numel() == 0:
                    continue
                g_np = g_flat.detach().cpu().numpy()
                layer_energy += float((g_np * g_np).sum())
                layer_count += g_np.size
                layer_maxabs = max(layer_maxabs, float(np.abs(g_np).max()))
            if layer_count > 0:
                layer_energy /= layer_count
            energy_traces[lname].append(layer_energy)
            maxabs_traces[lname].append(layer_maxabs)

    scores: "OrderedDict[str, float]" = OrderedDict()
    for lname in layer_param_names.keys():
        energies = np.asarray(energy_traces[lname], dtype=np.float64)
        maxabs = np.asarray(maxabs_traces[lname], dtype=np.float64)
        var_energy = float(np.var(energies)) if energies.size > 0 else 0.0
        var_maxabs = float(np.var(maxabs)) if maxabs.size > 0 else 0.0
        scores[lname] = var_energy + float(lambda_c) * var_maxabs

    return scores


# ----------------------------------------------------------------------
# ResNet-style block helpers
# ----------------------------------------------------------------------

def map_layer_to_block(layer_name: str) -> Optional[str]:
    """
    Map parameter prefix to a block name.
    - ResNet: conv1/bn1 -> stem; layer1-4.* -> layer1-4; fc -> head.
    - VGG: features.<idx> -> block1-5 by index ranges; classifier.* -> head.
    """
    # ResNet style
    if layer_name.startswith("layer1."):
        return "layer1"
    if layer_name.startswith("layer2."):
        return "layer2"
    if layer_name.startswith("layer3."):
        return "layer3"
    if layer_name.startswith("layer4."):
        return "layer4"
    if layer_name.startswith("conv1") or layer_name.startswith("bn1"):
        return "stem"
    if layer_name.startswith("fc"):
        return "head"

    # VGG style
    if layer_name.startswith("features."):
        try:
            idx = int(layer_name.split(".")[1])
        except (ValueError, IndexError):
            return None
        if 0 <= idx <= 4:
            return "block1"
        if 5 <= idx <= 9:
            return "block2"
        if 10 <= idx <= 16:
            return "block3"
        if 17 <= idx <= 23:
            return "block4"
        if 24 <= idx <= 30:
            return "block5"
    if layer_name.startswith("classifier"):
        return "head"
    return None


def summarize_resnet_blocks(
    layer_scores: "OrderedDict[str, float]",
    include_bn: bool = False,
) -> "OrderedDict[str, float]":
    """
    Aggregate per-layer scores to block-level averages for ResNet.
    Only conv/downsample conv are counted by default (BN is ignored to avoid dilution).
    Returns OrderedDict with keys in block order.
    """
    block_order = ["stem", "layer1", "layer2", "layer3", "layer4", "head"]
    sums = OrderedDict((b, 0.0) for b in block_order)
    counts = OrderedDict((b, 0) for b in block_order)

    for lname, score in layer_scores.items():
        block = map_layer_to_block(lname)
        if block is None:
            continue
        if not include_bn:
            segs = lname.split(".")
            if any(seg.startswith("bn") for seg in segs):
                continue
        sums[block] += float(score)
        counts[block] += 1

    block_scores: "OrderedDict[str, float]" = OrderedDict()
    for b in block_order:
        if counts[b] > 0:
            block_scores[b] = sums[b] / counts[b]
    return block_scores


def summarize_vgg_blocks(layer_scores: "OrderedDict[str, float]") -> "OrderedDict[str, float]":
    """
    Aggregate per-layer scores to VGG block-level averages.
    block1: features[0-4], block2: 5-9, block3: 10-16, block4: 17-23, block5: 24-30, head: classifier.*
    """
    block_order = ["block1", "block2", "block3", "block4", "block5", "head"]
    sums = OrderedDict((b, 0.0) for b in block_order)
    counts = OrderedDict((b, 0) for b in block_order)

    for lname, score in layer_scores.items():
        block = map_layer_to_block(lname)
        if block is None:
            continue
        sums[block] += float(score)
        counts[block] += 1

    block_scores: "OrderedDict[str, float]" = OrderedDict()
    for b in block_order:
        if counts[b] > 0:
            block_scores[b] = sums[b] / counts[b]
    return block_scores


def find_boundary(
    layer_scores: "OrderedDict[str, float]",
    lambda_c: float = 1.0,
    alpha: float = 1.0,
) -> str:
    """
    Select a boundary layer/block.
    - If encoder_layer_* style blocks exist (BERT/ViT style grouping), ignore the first and last
      blocks when possible, and pick the first block whose score >= mean + alpha*std among candidates;
      otherwise fall back to argmax over candidates.
    - For ResNet-like patterns: choose the trunk block with max aggregated score (layer1-4),
      then return the first layer belonging to that block.
    - Otherwise fall back to relative-drop heuristic across ordered scores.
    """
    if not layer_scores:
        raise ValueError("find_boundary: empty layer_scores")

    # ---- 变点统计：对序列 {u_k} 计算 T_k 并显著性筛选 ----
    def _cp_stats(values: List[float]) -> Tuple[List[float], int]:
        """
        Compute change-point statistic T_k for k in [1, L-1].
        T_k = (mean1 - mean2) / (var * (1/k + 1/(L-k))).
        Returns (cp_scores, best_idx) where best_idx is index in values (layer index) of selected boundary.
        """
        L = len(values)
        if L < 3:
            return [0.0] * L, L - 1
        vals = np.asarray(values, dtype=np.float64)
        cp_scores = [0.0] * L
        for k in range(1, L):  # split before k, after k
            mean1 = vals[:k].mean()
            mean2 = vals[k:].mean()
            var = vals.var() + 1e-8
            cp_scores[k] = (mean1 - mean2) / (var * (1.0 / k + 1.0 / (L - k)))
        cp_arr = np.asarray(cp_scores, dtype=np.float64)
        mu, sigma = cp_arr.mean(), cp_arr.std()
        # 显著性阈值：mu + 2*sigma
        thresh = mu + 2.0 * sigma
        # 在满足阈值的点中取 argmax，否则全局 argmax
        cand_idx = np.where(cp_arr >= thresh)[0]
        if cand_idx.size > 0:
            best_idx = int(cand_idx[np.argmax(cp_arr[cand_idx])])
        else:
            best_idx = int(np.argmax(cp_arr))
        return cp_scores, best_idx

    # 统一：对有序层分数做变点检测
    names = list(layer_scores.keys())
    scores = [layer_scores[n] for n in names]
    _, best_idx = _cp_stats(scores)
    return names[best_idx]


def layer_scores_to_lists(layer_scores: "OrderedDict[str, float]") -> Tuple[List[str], List[float]]:
    """Convert ordered dict -> parallel lists keeping order."""
    names = list(layer_scores.keys())
    scores = [layer_scores[n] for n in names]
    return names, scores
