# src/hsf/federated/aggregation.py

from typing import List, Tuple
import math

import torch


def fedavg(
    deltas: List[torch.Tensor],
    weights: List[int],
) -> torch.Tensor:
    """
    标准 FedAvg 聚合：加权平均 client 更新向量。
    """
    assert len(deltas) == len(weights) and len(deltas) > 0
    total_weight = float(sum(weights))
    agg = torch.zeros_like(deltas[0])
    for delta, w in zip(deltas, weights):
        agg += (float(w) / total_weight) * delta
    return agg


def krum(
    deltas: List[torch.Tensor],
    num_adv: int,
) -> torch.Tensor:
    """
    Krum 聚合（单选一个 update 的版本）。

    参数:
        deltas: 每个 client 的更新向量
        num_adv: 估计的恶意 client 数量 f

    返回:
        选择出来的那个 “最邻近” 的 update 向量。
    """
    n = len(deltas)
    assert n >= 2 * num_adv + 3, "Krum 要求 n >= 2f + 3"
    device = deltas[0].device

    # 预先展平成 2D tensor 方便算距离
    M = torch.stack([d.to(device) for d in deltas], dim=0)  # (n, d)

    # pairwise 距离矩阵
    # dist2[i, j] = ||delta_i - delta_j||^2
    dist2 = torch.cdist(M, M, p=2.0) ** 2  # (n, n)

    scores = []
    for i in range(n):
        # 排除自己，取与其他 n-2-f 个最近的距离和
        dists = dist2[i].clone()
        dists[i] = float('inf')
        m = n - num_adv - 2
        topk_vals, _ = torch.topk(dists, k=m, largest=False)
        scores.append(topk_vals.sum().item())

    # 选择得分最小的那个 index
    best_idx = min(range(n), key=lambda i: scores[i])
    return deltas[best_idx]


def trimmed_mean(
    deltas: List[torch.Tensor],
    trim_frac: float,
) -> torch.Tensor:
    """
    Trimmed Mean 聚合：在每个维度上去掉两端 alpha 分位。

    参数:
        deltas: 每个 client 的更新向量
        trim_frac: 去掉的比例（例如 0.1 表示每侧去掉 10%）

    返回:
        聚合后的 update 向量。
    """
    assert 0.0 <= trim_frac < 0.5
    n = len(deltas)
    k = int(math.floor(trim_frac * n))

    stacked = torch.stack(deltas, dim=0)  # (n, d)
    # 按 client 维排序
    sorted_vals, _ = torch.sort(stacked, dim=0)
    if k > 0:
        trimmed = sorted_vals[k : n - k, :]
    else:
        trimmed = sorted_vals
    return trimmed.mean(dim=0)


def coordinate_median(
    deltas: List[torch.Tensor],
) -> torch.Tensor:
    """
    坐标中位数聚合（Coordinate-wise Median）。
    """
    stacked = torch.stack(deltas, dim=0)  # (n, d)
    median, _ = torch.median(stacked, dim=0)
    return median
