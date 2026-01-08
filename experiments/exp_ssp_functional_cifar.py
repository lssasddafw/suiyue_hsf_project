# experiments/exp_ssp_functional_cifar.py
#
# Align functional SSP boundary with ResNet SSP pipeline:
# - ckpt_seed controls log naming
# - ssp_seed controls SSP sampling subset (subset indices printed)
# - boundary via compute_layer_scores + change-point selection (same as exp_ssp_boundary_cifar)

import argparse
import os
import copy
import random
from collections import OrderedDict
from typing import List, Dict

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsf.models.vision import create_model
from hsf.data.cifar import get_cifar_loaders
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, train_one_epoch, evaluate
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler
from hsf.utils.data_sampling import build_ssp_loader
from hsf.defense.boundary import (
    compute_layer_scores,
    summarize_resnet_blocks,
    summarize_vgg_blocks,
    map_layer_to_block,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/ssp_functional_cifar_resnet18.yaml")
    parser.add_argument("--ckpt_seed", type=int, default=1, help="Seed for ckpt/log naming")
    parser.add_argument("--ssp_seed", type=int, default=1, help="Seed for SSP sampling subset")
    return parser.parse_args()


def replace_classifier_for_target(model: nn.Module, target_num_classes: int):
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, target_num_classes)
    else:
        raise NotImplementedError("Only supports ResNet-style 'fc'.")


def apply_freeze_pattern(model: nn.Module, param_to_role: dict, freeze_role: str):
    for name, p in model.named_parameters():
        role = param_to_role.get(name, None)
        if role is None:
            p.requires_grad = True
        else:
            p.requires_grad = False if role == freeze_role else True


def pretrain_on_source(cfg: dict, device: torch.device, logger: ExperimentLogger) -> nn.Module:
    ds_src = cfg["datasets"]["source"]
    model_cfg = cfg["model"]
    pre_cfg = cfg["pretrain"]

    train_loader, val_loader = get_cifar_loaders(
        ds_src["name"],
        ds_src["root"],
        batch_size=ds_src["batch_size"],
        num_workers=ds_src.get("num_workers", 4),
    )

    model = create_model(model_cfg["name"], model_cfg["source_num_classes"]).to(device)

    ckpt_path = pre_cfg.get("save_path", None)
    resume_if_exists = pre_cfg.get("resume_if_exists", True)
    if ckpt_path is not None and resume_if_exists and os.path.exists(ckpt_path):
        print(f"[Pretrain] Loading existing checkpoint from {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        return model

    print("[Pretrain] Training on CIFAR-100")
    optimizer, scheduler = create_optimizer(model, pre_cfg)
    epochs = int(pre_cfg["epochs"])
    for epoch in range(epochs):
        with EpochProfiler() as prof:
            train_metrics = train_one_epoch(
                model,
                train_loader,
                device,
                optimizer,
                hsf=None,
                batch_transform=None,
                grad_attack=None,
            )
        val_metrics = evaluate(model, val_loader, device)
        if scheduler is not None:
            scheduler.step()

        metrics = {
            "phase": "pretrain",
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "epoch_time_sec": prof.wall_time,
            "max_gpu_mem_mb": (prof.max_mem_bytes / (1024.0 * 1024.0)) if prof.max_mem_bytes else None,
        }
        print(metrics)
        logger.log(metrics)

    if ckpt_path is not None:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
        print(f"[Pretrain] Saved checkpoint to {ckpt_path}")

    return model


def build_layer_param_mapping(model: nn.Module) -> "OrderedDict[str, List[str]]":
    mapping: "OrderedDict[str, List[str]]" = OrderedDict()
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        layer_name = ".".join(pname.split(".")[:-1]) or pname
        mapping.setdefault(layer_name, []).append(pname)
    return mapping


def assign_roles_from_boundary(layer_param_names: "OrderedDict[str, List[str]]", boundary_block: str, is_vgg: bool) -> Dict[str, str]:
    block_order = ["block1", "block2", "block3", "block4", "block5", "head"] if is_vgg else ["stem", "layer1", "layer2", "layer3", "layer4", "head"]
    if boundary_block not in block_order:
        raise ValueError(f"boundary_block {boundary_block} not in {block_order}")
    boundary_idx = block_order.index(boundary_block)
    param_to_role: Dict[str, str] = {}
    for layer_name, params in layer_param_names.items():
        block = map_layer_to_block(layer_name)
        if block is None:
            continue
        role = "G" if block_order.index(block) <= boundary_idx else "S"
        for pname in params:
            param_to_role[pname] = role
    return param_to_role


def run_transfer_variant(
    variant_name: str,
    model_init: nn.Module,
    param_to_role: dict,
    param_to_role_random: dict,
    device: torch.device,
    cfg: dict,
    logger: ExperimentLogger,
):
    ds_tgt = cfg["datasets"]["target"]
    model_cfg = cfg["model"]
    trans_cfg = cfg["transfer"]

    train_loader, val_loader = get_cifar_loaders(
        ds_tgt["name"],
        ds_tgt["root"],
        batch_size=ds_tgt["batch_size"],
        num_workers=ds_tgt.get("num_workers", 4),
    )

    model = copy.deepcopy(model_init).to(device)
    replace_classifier_for_target(model, model_cfg["target_num_classes"])

    if variant_name == "full":
        for _, p in model.named_parameters():
            p.requires_grad = True
    elif variant_name == "hsf_cut":
        apply_freeze_pattern(model, param_to_role, freeze_role="G")
    elif variant_name == "reverse_cut":
        reversed_map = {n: ("S" if r == "G" else "G") for n, r in param_to_role.items()}
        apply_freeze_pattern(model, reversed_map, freeze_role="G")
    elif variant_name == "random_cut":
        apply_freeze_pattern(model, param_to_role_random, freeze_role="G")
    else:
        raise ValueError(f"Unknown variant_name: {variant_name}")

    optimizer, scheduler = create_optimizer(model, trans_cfg)

    epochs = int(trans_cfg["epochs"])
    for epoch in range(epochs):
        with EpochProfiler() as prof:
            train_metrics = train_one_epoch(
                model,
                train_loader,
                device,
                optimizer,
                hsf=None,
                batch_transform=None,
                grad_attack=None,
            )
        val_metrics = evaluate(model, val_loader, device)
        if scheduler is not None:
            scheduler.step()

        metrics = {
            "phase": "transfer",
            "variant": variant_name,
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "epoch_time_sec": prof.wall_time,
            "max_gpu_mem_mb": (prof.max_mem_bytes / (1024.0 * 1024.0)) if prof.max_mem_bytes else None,
        }
        print(metrics)
        logger.log(metrics)

    return val_metrics["acc"]


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file {args.config} is empty or invalid YAML")

    set_seed(args.ckpt_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_cfg = cfg["experiment"]
    out_dir = os.path.join(exp_cfg["output_dir"], f"ckpt{args.ckpt_seed}_ssp{args.ssp_seed}")
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"{exp_cfg['name']}_ckpt{args.ckpt_seed}_ssp{args.ssp_seed}")

    # 1. Pretrain on CIFAR-100
    pretrained_model = pretrain_on_source(cfg, device, logger)

    # 2. SSP boundary (aligned with ResNet SSP)
    ds_src = cfg["datasets"]["source"]
    src_train_loader, _ = get_cifar_loaders(
        ds_src["name"],
        ds_src["root"],
        batch_size=ds_src["batch_size"],
        num_workers=ds_src.get("num_workers", 4),
    )
    ssp_batches = cfg["defense"]["boundary"]["num_init_batches"]
    ssp_loader, ssp_indices = build_ssp_loader(
        dataset=src_train_loader.dataset,
        batch_size=ds_src["batch_size"],
        num_batches=ssp_batches,
        sampling_seed=args.ssp_seed,
        num_workers=ds_src.get("num_workers", 4),
    )
    first16_idx = ssp_indices[:16]
    first16_labels = [int(src_train_loader.dataset[i][1]) for i in first16_idx]
    print(f"[Functional-SSP] ssp_seed={args.ssp_seed}, first16_idx={first16_idx}")
    print(f"[Functional-SSP] ssp_seed={args.ssp_seed}, first16_labels={first16_labels}")

    layer_param_names = build_layer_param_mapping(pretrained_model)
    is_vgg = "vgg" in cfg["model"]["name"].lower()
    layer_scores = compute_layer_scores(
        model=pretrained_model,
        layer_param_names=layer_param_names,
        dataloader=ssp_loader,
        device=device,
        lambda_c=cfg["defense"]["boundary"]["lambda_c"],
        max_batches=ssp_batches,
        exclude_bn=cfg["defense"]["boundary"].get("exclude_bn", False),
    )
    if is_vgg:
        block_scores = summarize_vgg_blocks(layer_scores)
        block_order_print = [b for b in ["block1", "block2", "block3", "block4", "block5", "head"] if b in block_scores]
    else:
        block_scores = summarize_resnet_blocks(layer_scores, include_bn=False)
        block_order_print = [b for b in ["stem", "layer1", "layer2", "layer3", "layer4", "head"] if b in block_scores]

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

    ordered_scores = [block_scores[b] for b in block_order_print]
    boundary_idx = cp_select(ordered_scores)
    boundary_block = block_order_print[boundary_idx] if block_order_print else None
    if boundary_block is None:
        raise ValueError("Failed to select boundary_block")
    print(f"[Functional-SSP] boundary_block={boundary_block}, block_scores={block_scores}")

    rng = random.Random(args.ssp_seed)
    candidate_blocks = [b for b in block_order_print if b not in {"stem", "head"}]
    boundary_block_rand = rng.choice(candidate_blocks) if candidate_blocks else boundary_block
    print(f"[Functional-SSP] random boundary_block={boundary_block_rand}")

    param_to_role = assign_roles_from_boundary(layer_param_names, boundary_block, is_vgg=is_vgg)
    param_to_role_random = assign_roles_from_boundary(layer_param_names, boundary_block_rand, is_vgg=is_vgg)

    # 3. Transfer training on CIFAR-10 with different variants
    variants = ["full", "hsf_cut", "reverse_cut", "random_cut"]
    results = []
    for v in variants:
        acc = run_transfer_variant(
            variant_name=v,
            model_init=pretrained_model,
            param_to_role=param_to_role,
            param_to_role_random=param_to_role_random,
            device=device,
            cfg=cfg,
            logger=logger,
        )
        results.append((v, acc))

    print("===== Functional Role Verification Summary (variant, CIFAR-10 acc) =====")
    for v, acc in results:
        print(f"{v:12s}: val_acc={acc:.4f}")
    logger.log({"first16_idx": first16_idx, "first16_labels": first16_labels, "ckpt_seed": args.ckpt_seed, "ssp_seed": args.ssp_seed})


if __name__ == "__main__":
    main()
