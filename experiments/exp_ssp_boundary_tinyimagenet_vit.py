# experiments/exp_ssp_boundary_tinyimagenet_vit.py

import argparse
import os
import re
from collections import OrderedDict
from typing import Dict, List

import torch
import yaml

from hsf.data.tiny_imagenet import get_tiny_imagenet_loaders
from hsf.defense.boundary import (
    compute_layer_scores,
)
from hsf.models.vision import create_model
from hsf.utils.logging import ExperimentLogger
from hsf.utils.plotting import plot_layer_scores, plot_block_scores
from hsf.utils.seed import set_seed
from hsf.utils.data_sampling import build_ssp_loader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SSP boundary on Tiny-ImageNet ViT-B/16")
    p.add_argument(
        "--config",
        type=str,
        default="configs/ssp_tinyimagenet_vit_b16.yaml",
        help="Path to config yaml",
    )
    p.add_argument("--ckpt_seed", type=int, default=1, help="Seed for ckpt/log naming")
    p.add_argument("--ssp_seed", type=int, default=1, help="Seed for SSP sampling subset")
    return p.parse_args()


def build_layer_param_mapping(model: torch.nn.Module) -> "OrderedDict[str, List[str]]":
    """
    通用分组：按参数前缀去掉最后一级（weight/bias），保持出现顺序。
    例：encoder.layers.0.self_attn.in_proj_weight -> encoder.layers.0.self_attn.in_proj
    """
    mapping: "OrderedDict[str, List[str]]" = OrderedDict()
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        layer_name = ".".join(pname.split(".")[:-1]) or pname
        mapping.setdefault(layer_name, []).append(pname)
    return mapping


def summarize_vit_blocks(layer_scores: "OrderedDict[str, float]") -> "OrderedDict[int, float]":
    """
    将 encoder_layer_i 作为一个 block，计算该 block 内所有参数 T_k 的平均值。
    只聚合 encoder.layers.encoder_layer_{i}.*，忽略 embeddings/head。
    """
    sums: Dict[int, float] = {}
    counts: Dict[int, int] = {}
    for lname, score in layer_scores.items():
        if "encoder_layer_" not in lname:
            continue
        parts = lname.split(".")
        try:
            idx_part = next(p for p in parts if p.startswith("encoder_layer_"))
            blk_idx = int(idx_part.split("_")[-1])
        except (StopIteration, ValueError):
            continue
        sums[blk_idx] = sums.get(blk_idx, 0.0) + float(score)
        counts[blk_idx] = counts.get(blk_idx, 0) + 1
    block_scores: "OrderedDict[int, float]" = OrderedDict()
    for k in sorted(sums.keys()):
        if counts[k] > 0:
            block_scores[k] = sums[k] / counts[k]
    return block_scores


def _reshape_pos_embedding(posemb: torch.Tensor, target_size: int) -> torch.Tensor:
    """
    Resize pos_embedding (1, 1+N, C) to match target image size; assumes patch_size=16.
    """
    patch_size = 16
    cls_tok, grid = posemb[:, :1], posemb[:, 1:]
    num_tokens = grid.shape[1]
    old_g = int(num_tokens**0.5)
    new_g = target_size // patch_size
    if old_g * old_g != num_tokens or new_g <= 0:
        return posemb
    grid = grid.reshape(1, old_g, old_g, -1).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(grid, size=(new_g, new_g), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_g * new_g, -1)
    return torch.cat([cls_tok, grid], dim=1)


def adapt_model_for_image_size(model: torch.nn.Module, image_size: int) -> None:
    """
    Set model.image_size and resize its own pos_embedding to the target grid.
    """
    if not hasattr(model, "encoder") or not hasattr(model.encoder, "pos_embedding"):
        return
    pe = model.encoder.pos_embedding
    if pe is None or not isinstance(pe, torch.nn.Parameter):
        return
    with torch.no_grad():
        new_pe = _reshape_pos_embedding(pe.data, image_size)
        if new_pe.shape != pe.shape:
            model.encoder.pos_embedding = torch.nn.Parameter(new_pe)
        else:
            pe.copy_(new_pe)
    model.image_size = image_size


def load_checkpoint(model: torch.nn.Module, ckpt_path: str, image_size: int) -> None:
    def _resize_pos_embedding(state_dict: dict) -> dict:
        """
        Resize positional embedding from checkpoint to match current model grid.
        Assumes torchvision ViT layout: encoder.pos_embedding with CLS + grid tokens.
        """
        key = "encoder.pos_embedding"
        if key not in state_dict:
            return state_dict
        posemb = state_dict[key]
        target = model.encoder.pos_embedding
        if posemb.shape == target.shape:
            return state_dict
        state_dict[key] = _reshape_pos_embedding(posemb, image_size)
        print(f"[SSP][ViT] resized pos_embedding from {posemb.shape} to {state_dict[key].shape}")
        return state_dict

    if not ckpt_path or not os.path.isfile(ckpt_path):
        print(f"[SSP][ViT] checkpoint not found, skip loading: {ckpt_path}")
        return
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict):
        if "model_state" in state:
            state = state["model_state"]
        elif "state_dict" in state:
            state = state["state_dict"]
    state = _resize_pos_embedding(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[SSP][ViT] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[SSP][ViT] Unexpected keys: {len(unexpected)}")


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    ssp_cfg = cfg["ssp"]

    # allow ckpt_seed override from config or config filename (_s{N}.yaml)
    ckpt_seed_cfg = model_cfg.get("ckpt_seed", None)
    if ckpt_seed_cfg is not None:
        args.ckpt_seed = int(ckpt_seed_cfg)
    else:
        m = re.search(r"_s(\d+)\.ya?ml$", os.path.basename(args.config))
        if m:
            args.ckpt_seed = int(m.group(1))

    set_seed(args.ckpt_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = os.path.join(exp_cfg["output_dir"], f"ckpt{args.ckpt_seed}_ssp{args.ssp_seed}")
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"{exp_cfg['name']}_ckpt{args.ckpt_seed}_ssp{args.ssp_seed}")

    # data
    # ViT-B/16 预设 224 输入，若配置给出不同尺寸，强制改为 224 以匹配权重与 patch grid
    img_size = ds_cfg.get("image_size", 224)

    train_loader, _ = get_tiny_imagenet_loaders(
        root=ds_cfg["root"],
        split=ds_cfg.get("split", "train"),
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 8),
        image_size=img_size,
        shuffle=ds_cfg.get("shuffle", True),
    )
    # SSP sampling subset controlled by ssp_seed
    ssp_loader, ssp_indices = build_ssp_loader(
        dataset=train_loader.dataset,
        batch_size=ds_cfg["batch_size"],
        num_batches=ssp_cfg.get("num_batches", 10),
        sampling_seed=args.ssp_seed,
        num_workers=ds_cfg.get("num_workers", 8),
    )
    first16_idx = ssp_indices[:16]
    first16_labels = [train_loader.dataset[i][1] for i in first16_idx]
    print(f"[SSP][ViT] ckpt_seed={args.ckpt_seed}, ssp_seed={args.ssp_seed}, first16_idx={first16_idx}")
    print(f"[SSP][ViT] first16_labels={first16_labels}")

    # model
    model = create_model(model_cfg["name"], num_classes=model_cfg["num_classes"]).to(device)
    adapt_model_for_image_size(model, img_size)
    load_checkpoint(model, model_cfg.get("checkpoint", ""), img_size)

    layer_param_names = build_layer_param_mapping(model)

    lambda_values = ssp_cfg.get("lambda_values", 1.0)
    # 兼容标量写法（lambda_values: 1.0），统一转成列表
    if not isinstance(lambda_values, (list, tuple)):
        lambda_values = [lambda_values]
    boundary_alpha = ssp_cfg.get("boundary_alpha", 1.0)
    num_batches = ssp_cfg.get("num_batches", 10)

    # compute scores once (lambda only affects boundary rule)
    layer_scores = compute_layer_scores(
        model=model,
        layer_param_names=layer_param_names,
        dataloader=ssp_loader,
        device=device,
        lambda_c=ssp_cfg.get("lambda_c", 1.0),
        max_batches=num_batches,
    )
    block_scores = summarize_vit_blocks(layer_scores)
    if not block_scores:
        print("[SSP][ViT] Warning: no encoder_layer_* blocks found.")
    else:
        print("[SSP][ViT] block-level scores:")
        for k in sorted(block_scores.keys()):
            print(f"[SSP][ViT] block={k}, avg_score={block_scores[k]:.3e}")

    # 变点检测函数
    def cp_select(vals):
        import numpy as np
        L = len(vals)
        if L < 3:
            return L - 1
        vals = np.asarray(vals, dtype=np.float64)
        cp = np.zeros(L)
        var = vals.var() + 1e-8
        for k in range(1, L):
            mean1 = vals[:k].mean()
            mean2 = vals[k:].mean()
            cp[k] = (mean1 - mean2) / (var * (1.0 / k + 1.0 / (L - k)))
        mu, sigma = cp.mean(), cp.std()
        thresh = mu + 2 * sigma
        cand = np.where(cp >= thresh)[0]
        if cand.size > 0:
            return int(cand[np.argmax(cp[cand])])
        return int(np.argmax(cp))

    for lam in lambda_values:
        if block_scores:
            keys_sorted = sorted(block_scores.keys())
            ordered_vals = [block_scores[k] for k in keys_sorted]
            boundary_pos = cp_select(ordered_vals)
            boundary_block = keys_sorted[boundary_pos]
        else:
            boundary_block = None

        block_vals = list(block_scores.values())
        max_score = max(block_vals) if block_vals else float("nan")
        min_score = min(block_vals) if block_vals else float("nan")
        mean_score = sum(block_vals) / len(block_vals) if block_vals else float("nan")

        logger.log(
            {
                "ckpt_seed": args.ckpt_seed,
                "ssp_seed": args.ssp_seed,
                "lambda_c": lam,
                "boundary_block": boundary_block,
                "block_scores": block_scores,
                "max_score": max_score,
                "min_score": min_score,
                "mean_score": mean_score,
                "first16_idx": first16_idx,
                "first16_labels": first16_labels,
            }
        )

        # block 柱状图
        block_names_str = [str(k) for k in block_scores.keys()]
        block_vals = [block_scores[k] for k in block_scores.keys()]
        fig_path = os.path.join(logger.root, f"boundary_ckpt{args.ckpt_seed}_ssp{args.ssp_seed}.png")
        plot_block_scores(
            block_scores=block_vals,
            block_names=block_names_str,
            boundary_block=str(boundary_block) if boundary_block is not None else None,
            out_path=fig_path,
            title=f"ViT SSP block scores (ckpt={args.ckpt_seed}, ssp={args.ssp_seed})",
            plot_style="line",
        )
        layer_names = list(layer_scores.keys())
        layer_vals = [layer_scores[name] for name in layer_names]
        layer_fig = os.path.join(logger.root, f"layer_ckpt{args.ckpt_seed}_ssp{args.ssp_seed}.png")
        short_labels = [f"{i}" for i in range(len(layer_names))]
        plot_layer_scores(
            layer_names=layer_names,
            scores=layer_vals,
            boundary_layer=None,
            short_labels=short_labels,
            out_path=layer_fig,
            title=f"ViT SSP layer scores (ckpt={args.ckpt_seed}, ssp={args.ssp_seed})",
            plot_style="line",
        )
        print(
            f"[SSP][ViT] lambda={lam}, boundary_block={boundary_block}, "
            f"T_k: min={min_score:.3e}, max={max_score:.3e}, mean={mean_score:.3e}, "
            f"fig={fig_path}"
        )


if __name__ == "__main__":
    main()
