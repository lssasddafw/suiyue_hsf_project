# experiments/exp_ssp_transfer_cifar.py

import argparse
import copy
import os
import random
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from hsf.models.vision import create_model
from hsf.data.cifar import get_cifar_loaders
from hsf.defense.hsf_core import HSFDefense
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, evaluate
from hsf.utils.logging import ExperimentLogger


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ssp_transfer_cifar100_to_cifar10_resnet18.yaml",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def set_requires_grad(
    model: nn.Module,
    layer_param_names,
    frozen_layers: List[str],
):
    """
    根据 layer_param_names 和 frozen_layers 设置每个参数的 requires_grad。
    """
    freeze_set = set(frozen_layers)

    for p in model.parameters():
        p.requires_grad = True

    for layer_name, param_names in layer_param_names.items():
        if layer_name in freeze_set:
            for pname in param_names:
                for n, p in model.named_parameters():
                    if n == pname:
                        p.requires_grad = False
                        break


def train_one_stage(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    optimizer_cfg: dict,
    desc: str,
):
    optimizer, scheduler = create_optimizer(model, optimizer_cfg)
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            running_correct += (logits.argmax(dim=1) == y).float().sum().item()
            running_total += y.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_metrics = evaluate(model, val_loader, device)

        print(
            f"[{desc}] epoch={epoch} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}"
        )


def build_transfer_model(base_model: nn.Module, num_classes: int) -> nn.Module:
    """
    基于预训练模型构建迁移模型：只改最后分类层。
    这里只写 ResNet 分支，你如果用别的架构自己加。
    """
    model = copy.deepcopy(base_model)
    if hasattr(model, "fc"):
        in_feat = model.fc.in_features
        model.fc = nn.Linear(in_feat, num_classes)
    else:
        raise RuntimeError("build_transfer_model: 请根据你的模型结构补充实现。")
    return model


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = cfg.get("seed", 42)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_cfg["name"])

    # ---------------------- 预训练阶段：CIFAR-100 ---------------------- #
    pre_ds_cfg = cfg["pretrain_dataset"]
    train_loader_100, val_loader_100 = get_cifar_loaders(
        name=pre_ds_cfg["name"],
        root=pre_ds_cfg["root"],
        batch_size=pre_ds_cfg["batch_size"],
        num_workers=pre_ds_cfg.get("num_workers", 4),
    )

    model_cfg = cfg["model"]
    model_pre = create_model(
        model_cfg["name"],
        num_classes=model_cfg["num_classes_pretrain"],
    ).to(device)

    train_cfg = cfg["training"]
    opt_cfg = {
        "lr": train_cfg["lr"],
        "momentum": train_cfg["momentum"],
        "weight_decay": train_cfg["weight_decay"],
        "scheduler": train_cfg["scheduler"],
        "epochs": train_cfg["pretrain_epochs"],
    }

    print("[SSP-Transfer] Pretraining on CIFAR-100...")
    train_one_stage(
        model=model_pre,
        train_loader=train_loader_100,
        val_loader=val_loader_100,
        device=device,
        epochs=train_cfg["pretrain_epochs"],
        optimizer_cfg=opt_cfg,
        desc="pretrain_cifar100",
    )

    # ---------------------- HSF 边界估计 ---------------------- #
    ssp_cfg = cfg["ssp"]
    hsf = HSFDefense(
        model=model_pre,
        device=device,
        boundary_lambda_c=ssp_cfg["lambda_c"],
        proj_dim=ssp_cfg.get("proj_dim", 128),
        quantile_q=ssp_cfg.get("quantile_q", 0.99),
        gmm_components=ssp_cfg.get("gmm_components", 2),
        gmm_max_iter=ssp_cfg.get("gmm_max_iter", 10),
        ema_beta=ssp_cfg.get("ema_beta", 0.0),
        shadow_update_interval=ssp_cfg.get("shadow_update_interval", 0),
        inertia_gamma=ssp_cfg.get("inertia_gamma", 0.1),
        inertia_beta=ssp_cfg.get("inertia_beta", 1.0),
        inertia_buffer=ssp_cfg.get("inertia_buffer", 0.1),
        repair_lambda=ssp_cfg.get("repair_lambda", 0.5),
        special_eta_min=ssp_cfg.get("special_eta_min", 0.0),
        special_eta_min_head=ssp_cfg.get("special_eta_min_head", None),
        special_eta_head_mult=ssp_cfg.get("special_eta_head_mult", 1.0),
        trusted_maxlen=ssp_cfg.get("trusted_maxlen", 200),
        trusted_outlier_alpha=ssp_cfg.get("trusted_outlier_alpha", 0.05),
        kl_rho=ssp_cfg.get("kl_rho", 0.5),
        kl_samples=ssp_cfg.get("kl_samples", 128),
        threshold_eta=ssp_cfg.get("threshold_eta", 0.05),
        proto_xi_scale=ssp_cfg.get("proto_xi_scale", 1.0),
        mode="boundary_only",
        random_boundary_seed=None,
    )

    hsf.initialize_boundary(
        train_loader=train_loader_100,
        num_batches=ssp_cfg["num_batches"],
    )
    G_layers, S_layers = hsf.get_layer_groups()
    print(
        f"[SSP-Transfer] boundary_index={hsf.boundary_index}, "
        f"|G|={len(G_layers)}, |S|={len(S_layers)}"
    )

    # ---------------------- 迁移阶段：CIFAR-10 ---------------------- #
    tr_ds_cfg = cfg["transfer_dataset"]
    train_loader_10, val_loader_10 = get_cifar_loaders(
        name=tr_ds_cfg["name"],
        root=tr_ds_cfg["root"],
        batch_size=tr_ds_cfg["batch_size"],
        num_workers=tr_ds_cfg.get("num_workers", 4),
    )

    model_hsf_cut = build_transfer_model(
        model_pre, num_classes=model_cfg["num_classes_transfer"]
    ).to(device)
    model_random_cut = build_transfer_model(
        model_pre, num_classes=model_cfg["num_classes_transfer"]
    ).to(device)
    model_reverse_cut = build_transfer_model(
        model_pre, num_classes=model_cfg["num_classes_transfer"]
    ).to(device)

    all_layers = list(hsf.layer_order)
    rnd_layers = all_layers[:]
    random.shuffle(rnd_layers)
    split_idx = len(rnd_layers) // 2
    rnd_G = rnd_layers[:split_idx]
    rnd_S = rnd_layers[split_idx:]

    # HSF-Cut: 冻结 G
    set_requires_grad(
        model=model_hsf_cut,
        layer_param_names=hsf.layer_param_names,
        frozen_layers=G_layers,
    )
    # Random-Cut: 冻结 rnd_G
    set_requires_grad(
        model=model_random_cut,
        layer_param_names=hsf.layer_param_names,
        frozen_layers=rnd_G,
    )
    # Reverse-Cut: 冻结 S
    set_requires_grad(
        model=model_reverse_cut,
        layer_param_names=hsf.layer_param_names,
        frozen_layers=S_layers,
    )

    opt_transfer_cfg = {
        "lr": train_cfg["lr"],
        "momentum": train_cfg["momentum"],
        "weight_decay": train_cfg["weight_decay"],
        "scheduler": train_cfg["scheduler"],
        "epochs": train_cfg["transfer_epochs"],
    }

    print("[SSP-Transfer] Fine-tuning on CIFAR-10 (HSF-Cut)...")
    train_one_stage(
        model=model_hsf_cut,
        train_loader=train_loader_10,
        val_loader=val_loader_10,
        device=device,
        epochs=train_cfg["transfer_epochs"],
        optimizer_cfg=opt_transfer_cfg,
        desc="transfer_hsf_cut",
    )
    val_hsf = evaluate(model_hsf_cut, val_loader_10, device)

    print("[SSP-Transfer] Fine-tuning on CIFAR-10 (Random-Cut)...")
    train_one_stage(
        model=model_random_cut,
        train_loader=train_loader_10,
        val_loader=val_loader_10,
        device=device,
        epochs=train_cfg["transfer_epochs"],
        optimizer_cfg=opt_transfer_cfg,
        desc="transfer_random_cut",
    )
    val_random = evaluate(model_random_cut, val_loader_10, device)

    print("[SSP-Transfer] Fine-tuning on CIFAR-10 (Reverse-Cut)...")
    train_one_stage(
        model=model_reverse_cut,
        train_loader=train_loader_10,
        val_loader=val_loader_10,
        device=device,
        epochs=train_cfg["transfer_epochs"],
        optimizer_cfg=opt_transfer_cfg,
        desc="transfer_reverse_cut",
    )
    val_reverse = evaluate(model_reverse_cut, val_loader_10, device)

    logger.log(
        {
            "seed": seed,
            "boundary_index": int(hsf.boundary_index),
            "num_G_layers": len(G_layers),
            "num_S_layers": len(S_layers),
            "acc_hsf_cut": float(val_hsf["acc"]),
            "acc_random_cut": float(val_random["acc"]),
            "acc_reverse_cut": float(val_reverse["acc"]),
        }
    )
    print(
        f"[SSP-Transfer][Final] HSF-Cut={val_hsf['acc']:.4f}, "
        f"Random-Cut={val_random['acc']:.4f}, "
        f"Reverse-Cut={val_reverse['acc']:.4f}"
    )


if __name__ == "__main__":
    main()
