# src/hsf/utils/plotting.py

from typing import List, Optional

import matplotlib.pyplot as plt


def plot_layer_scores(
    layer_names: List[str],
    scores: List[float],
    boundary_layer: Optional[str] = None,
    boundary_index: Optional[int] = None,
    boundary_block: Optional[str] = None,
    block_labels: Optional[List[Optional[str]]] = None,
    short_labels: Optional[List[str]] = None,
    out_path: Optional[str] = None,
    title: str = "",
    plot_style: str = "bar",
):
    """
    Draw per-layer scores; optionally shade a boundary block and highlight one layer.
    - layer_names/scores: parallel lists.
    - boundary_layer: highlight a single bar.
    - boundary_block + block_labels: shade the block region.
    - boundary_index: backward-compat; will map to boundary_layer if provided.
    """
    if boundary_layer is None and boundary_index is not None:
        if 0 <= boundary_index < len(layer_names):
            boundary_layer = layer_names[boundary_index]

    x = list(range(len(scores)))
    fig, ax = plt.subplots(figsize=(12, 4))

    # block-based coloring
    color_map = {
        # ResNet style
        "stem": "#8da0cb",
        "layer1": "#66c2a5",
        "layer2": "#fc8d62",
        "layer3": "#e78ac3",
        "layer4": "#a6d854",
        "head": "#ffd92f",
        # VGG style
        "block1": "#66c2a5",
        "block2": "#fc8d62",
        "block3": "#e78ac3",
        "block4": "#a6d854",
        "block5": "#ffd92f",
        None: "#a9a9a9",
    }
    if block_labels is not None and len(block_labels) == len(scores):
        colors = [color_map.get(b, "#a9a9a9") for b in block_labels]
    else:
        colors = "#4c72b0"

    eps = 1e-8
    scores_safe = [max(s, eps) for s in scores]
    plot_style = (plot_style or "bar").lower()
    if plot_style == "line":
        ax.plot(x, scores_safe, marker="o", color="#4c72b0", linewidth=2)
    else:
        ax.bar(x, scores_safe, color=colors)
    ax.set_yscale("log")

    # 不再对 boundary 做任何高亮/红框，保持纯柱状图

    labels = short_labels if short_labels is not None and len(short_labels) == len(layer_names) else layer_names
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Score $T_k$ (log scale)")
    if title:
        ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_block_scores(
    block_scores: List[float],
    block_names: List[str],
    boundary_block: Optional[str] = None,
    out_path: Optional[str] = None,
    title: str = "",
    plot_style: str = "bar",
):
    """
    Simple bar chart for block-level scores.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    eps = 1e-8
    block_scores_safe = [max(s, eps) for s in block_scores]
    x = list(range(len(block_scores)))
    plot_style = (plot_style or "bar").lower()
    if plot_style == "line":
        ax.plot(x, block_scores_safe, marker="o", color="#66c2a5", linewidth=2)
    else:
        ax.bar(x, block_scores_safe, color="#66c2a5")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(block_names, rotation=0)
    ax.set_xlabel("Block")
    ax.set_ylabel("Avg score (log scale)")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=300)
    plt.close(fig)
