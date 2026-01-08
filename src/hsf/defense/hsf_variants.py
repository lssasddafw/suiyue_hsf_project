# src/hsf/defense/hsf_variants.py

from typing import List, Tuple, Iterable, Optional
import random


def split_layers_for_mode(
    layer_names: Iterable[str],
    boundary_layer: Optional[str],
    mode: str = "full",
    random_seed: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    """
    根据 variant/mode 把所有 layer 分成两组：
    - shared_layers: 视作泛化层 G
    - specialized_layers: 视作特化层 S

    参数:
        layer_names: 以模型深度顺序排列的层名序列。
        boundary_layer: "full"/"random_boundary" 模式下的边界层名。
        mode:
            - "full": boundary_layer 之前为 G，之后为 S
            - "global_reject": 所有层都是 G (S 为空)
            - "global_repair": 所有层都是 S (G 为空)
            - "random_boundary": 忽略 boundary_layer，随机选一层做分界
        random_seed: random_boundary 时使用的随机种子。

    返回:
        (shared_layers, specialized_layers)
    """
    names = list(layer_names)
    if not names:
        return [], []

    mode = mode.lower()
    if mode not in {"full", "global_reject", "global_repair", "random_boundary"}:
        raise ValueError(f"Unknown HSF variant mode: {mode}")

    # global_* 模式不需要 boundary
    if mode == "global_reject":
        return names, []   # 全部当 G 层
    if mode == "global_repair":
        return [], names   # 全部当 S 层

    # 剩下的模式需要一个有效的 boundary index
    if mode == "random_boundary":
        rnd = random.Random(random_seed)
        # 在 [0, len(names)-2] 中选一个 index，保证两侧都有层（至少1层）
        if len(names) <= 1:
            # 单层模型，退化情况：全部视为 S
            return [], names
        idx = rnd.randint(0, len(names) - 2)
        boundary_idx = idx
    else:
        # mode == "full"
        if boundary_layer is None:
            # 没有 boundary 信息，只能退化成全 G
            return names, []
        try:
            boundary_idx = names.index(boundary_layer)
        except ValueError:
            # 找不到 boundary_layer，退化成全 G
            boundary_idx = len(names) - 1

    shared_layers = names[: boundary_idx + 1]       # <= boundary
    specialized_layers = names[boundary_idx + 1 :]  # > boundary
    return shared_layers, specialized_layers
