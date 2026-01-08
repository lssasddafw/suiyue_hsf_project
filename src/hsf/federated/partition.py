# src/hsf/federated/partition.py

from typing import Dict, List
import numpy as np


def noniid_dirichlet_partition(
    labels: List[int],
    num_clients: int,
    alpha: float,
    min_size: int = 10,
) -> Dict[int, List[int]]:
    """
    使用 Dirichlet 分布在标签空间上进行 Non-IID 划分。

    参数:
        labels: 长度为 N 的标签列表或数组（例如 dataset.targets）
        num_clients: 客户端数量
        alpha: Dirichlet 参数（越小越 Non-IID）
        min_size: 每个 client 至少要有的样本数

    返回:
        dict: client_id -> [sample_indices...]
    """
    labels = np.array(labels)
    num_classes = int(labels.max() + 1)
    n_samples = len(labels)

    # 按类别把 index 分组
    class_indices = [np.where(labels == k)[0] for k in range(num_classes)]

    while True:
        client_indices = [[] for _ in range(num_clients)]

        for k in range(num_classes):
            idx_k = class_indices[k]
            np.random.shuffle(idx_k)
            # 对 num_clients 个 client 采一组 Dirichlet 权重
            proportions = np.random.dirichlet(alpha=alpha * np.ones(num_clients))
            # 按权重切片
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            splits = np.split(idx_k, proportions)
            for cid in range(num_clients):
                client_indices[cid].extend(splits[cid].tolist())

        # 检查所有 client 是否满足最小样本数
        sizes = [len(cid_idx) for cid_idx in client_indices]
        if min(sizes) >= min_size:
            break

    return {cid: idxs for cid, idxs in enumerate(client_indices)}
