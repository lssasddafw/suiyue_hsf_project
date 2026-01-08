# experiments/exp_ssp_boundary_cifar.py
#
# SSP boundary analysis for CIFAR models.
# - ckpt_seed controls which checkpoint you load (and log naming).
# - ssp_seed controls which batches are sampled for SSP (truly changes data).
# - exclude_bn (from config) can drop BN params; audit prints show actual usage.

import argparse
import os
from collections import OrderedDict
from pathlib import Path
from typing import List

import numpy as np
import yaml
import torch

from hsf.models.vision import create_model
from hsf.data.cifar import get_cifar_loaders
from hsf.utils.seed import set_seed
from hsf.utils.logging import ExperimentLogger
from hsf.utils.data_sampling import build_ssp_loader
from hsf.defense.boundary import (
    compute_layer_scores,
    summarize_resnet_blocks,
    summarize_vgg_blocks,
    map_layer_to_block,
)
from hsf.utils.plotting import plot_layer_scores, plot_block_scores


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ssp_cifar_resnet18.yaml",
        help="SSP experiment config path",
    )
    parser.add_argument(
        "--ckpt_seed",
        type=int,
        default=1,
        help="Seed identifier for checkpoint selection/log naming.",
    )
    parser.add_argument(
        "--ssp_seed",
        type=int,
        default=1,
        help="Sampling seed for SSP batches (affects which data are used).",
    )
    return parser.parse_args()


def build_layer_param_mapping(model: torch.nn.Module) -> "OrderedDict[str, List[str]]":
    mapping: "OrderedDict[str, List[str]]" = OrderedDict()
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        layer_name = ".".join(pname.split(".")[:-1]) or pname
        mapping.setdefault(layer_name, []).append(pname)
    return mapping


def main():
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # ckpt_seed affects loading/log naming; SSP sampling uses ssp_seed.
    set_seed(args.ckpt_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_cfg = cfg["experiment"]
    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    ssp_cfg = cfg["ssp"]

    bn_tag = "nobn" if ssp_cfg.get("exclude_bn", False) else "withbn"
    base_out = exp_cfg["output_dir"]
    run_out = os.path.join(base_out, f"ckpt{args.ckpt_seed}_{bn_tag}", f"ssp{args.ssp_seed}")
    Path(run_out).mkdir(parents=True, exist_ok=True)

    logger = ExperimentLogger(
        base_dir=run_out,
        prefix=f"{exp_cfg['name']}_ckpt{args.ckpt_seed}_ssp{args.ssp_seed}_{bn_tag}",
    )

    print(f"[SSP] ckpt seed = {args.ckpt_seed}")
    print(f"[SSP] sampling seed = {args.ssp_seed}")
    print(f"[SSP] exclude_bn = {ssp_cfg.get('exclude_bn', False)} ({bn_tag})")

    # Data: use test set for SSP, but sample a seed-dependent subset.
    _, test_loader = get_cifar_loaders(
        name=ds_cfg["name"],
        root=ds_cfg["root"],
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
    )
    ssp_loader, ssp_indices = build_ssp_loader(
        dataset=test_loader.dataset,
        batch_size=ds_cfg["batch_size"],
        num_batches=ssp_cfg["num_batches"],
        sampling_seed=args.ssp_seed,
        num_workers=ds_cfg.get("num_workers", 4),
    )
    first16_idx = ssp_indices[:16]
    first16_labels = [int(test_loader.dataset[i][1]) for i in first16_idx]
    print(f"[SSP] first16_idx={first16_idx}")
    print(f"[SSP] first16_labels={first16_labels}")

    # Model
    model = create_model(
        model_cfg["name"],
        num_classes=model_cfg["num_classes"],
    ).to(device)
    ckpt_path = model_cfg.get("checkpoint", "")
    if ckpt_path:
        if os.path.isfile(ckpt_path):
            state = torch.load(ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"[SSP] Loaded checkpoint: {ckpt_path}, missing={len(missing)}, unexpected={len(unexpected)}")
        else:
            print(f"[SSP] WARNING: checkpoint not found, using random init: {ckpt_path}")

    # 1) Layer scores
    layer_param_names = build_layer_param_mapping(model)
    layer_scores = compute_layer_scores(
        model=model,
        layer_param_names=layer_param_names,
        dataloader=ssp_loader,
        device=device,
        lambda_c=ssp_cfg.get("lambda_c", 1.0),
        max_batches=ssp_cfg["num_batches"],
        exclude_bn=ssp_cfg.get("exclude_bn", False),
    )

    # 2) Block aggregation + boundary selection
    is_vgg = "vgg" in model_cfg["name"].lower()
    if is_vgg:
        block_scores = summarize_vgg_blocks(layer_scores)
        block_order_print = [b for b in ["block1", "block2", "block3", "block4", "block5", "head"] if b in block_scores]
        candidate_blocks = [b for b in block_order_print if b != "block1"]
    else:
        block_scores = summarize_resnet_blocks(layer_scores, include_bn=False)
        block_order_print = [b for b in ["stem", "layer1", "layer2", "layer3", "layer4", "head"] if b in block_scores]
        candidate_blocks = [b for b in block_order_print if b not in {"stem", "layer1"}]

    def cp_select(vals):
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

    ordered_scores = [block_scores[b] for b in candidate_blocks] if candidate_blocks else [block_scores[b] for b in block_order_print]
    boundary_idx = cp_select(ordered_scores)
    boundary_block = (
        candidate_blocks[boundary_idx]
        if candidate_blocks
        else (block_order_print[boundary_idx] if block_order_print else None)
    )

    print("[SSP] VGG block-level scores:" if is_vgg else "[SSP] ResNet block-level scores:")
    for blk in block_order_print:
        if blk in block_scores:
            print(f"[SSP] block={blk}, avg_score={block_scores[blk]:.3e}")

    if boundary_block is None:
        print("[SSP] Warning: no trunk block scores found; cannot select boundary.")
    else:
        print(f"[SSP] ssp_seed={args.ssp_seed}, boundary_block={boundary_block}")

    # 3) per-layer print
    for name, score in layer_scores.items():
        print(f"[SSP] layer={name}, raw_score={score:.3e}")

    # 4) Visualization
    layer_names_all = list(layer_scores.keys())
    scores_all = list(layer_scores.values())
    block_labels_all = [map_layer_to_block(n) for n in layer_names_all]
    boundary_layer = next((n for n, blk in zip(layer_names_all, block_labels_all) if blk == boundary_block), None)

    layer_names = []
    scores = []
    block_labels = []
    for n, s, b in zip(layer_names_all, scores_all, block_labels_all):
        if b == "head":
            continue
        layer_names.append(n)
        scores.append(s)
        block_labels.append(b)

    out_png = os.path.join(logger.root, f"ssp_boundary_seed{args.ssp_seed}.png")
    plot_layer_scores(
        layer_names=layer_names,
        scores=scores,
        boundary_layer=boundary_layer,
        boundary_block=boundary_block,
        block_labels=block_labels,
        out_path=out_png,
        title=f"SSP scores (seed={args.ssp_seed})",
    )
    print(f"[SSP] figure saved to {out_png}")

    if block_scores:
        block_names = [b for b in block_order_print if b in block_scores and b != "head"]
        block_vals = [block_scores[b] for b in block_names]
        out_block_png = os.path.join(logger.root, f"ssp_block_seed{args.ssp_seed}.png")
        plot_block_scores(
            block_scores=block_vals,
            block_names=block_names,
            boundary_block=boundary_block,
            out_path=out_block_png,
            title=f"Block scores (ckpt={args.ckpt_seed}, ssp={args.ssp_seed})",
        )
        print(f"[SSP] block figure saved to {out_block_png}")

    logger.log(
        {
            "ckpt_seed": args.ckpt_seed,
            "ssp_seed": args.ssp_seed,
            "exclude_bn": ssp_cfg.get("exclude_bn", False),
            "boundary_block": boundary_block,
            "block_scores": block_scores,
            "layer_scores": layer_scores,
            "first16_idx": first16_idx,
            "first16_labels": first16_labels,
        }
    )


if __name__ == "__main__":
    main()
