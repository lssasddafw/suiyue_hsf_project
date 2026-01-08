# experiments/train_clean_tinyimagenet_vit.py
#
# Clean fine-tune ViT-B/16 on Tiny-ImageNet with ImageNet pretrained weights.
# Saves best/last per seed, controls all RNGs, logs sanity checks.

import argparse
import os
import random
from functools import partial
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights

from hsf.utils.seed import set_seed
from hsf.utils.logging import ExperimentLogger


def _ckpt_name(seed: int) -> str:
    return f"ckpt_vit_b16_tiny_seed{seed}.pth"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean fine-tune ViT-B/16 on Tiny-ImageNet")
    p.add_argument("--config", type=str, default="configs/clean_tinyimagenet_vit_b16.yaml")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out_dir", type=str, default=None, help="Override output dir; default from config")
    return p.parse_args()


def _worker_init_fn(worker_id: int, base_seed: int) -> None:
    s = base_seed + worker_id
    random.seed(s)
    np.random.seed(s)


def build_loaders(root: str, batch_size: int, num_workers: int, image_size: int, generator: torch.Generator) -> Tuple[DataLoader, DataLoader]:
    normalize = transforms.Normalize(
        mean=[0.4802, 0.4481, 0.3975],
        std=[0.2302, 0.2265, 0.2262],
    )
    train_tf = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    train_set = datasets.ImageFolder(os.path.join(root, "train"), transform=train_tf)
    val_set = datasets.ImageFolder(os.path.join(root, "val"), transform=val_tf)

    worker_init_fn = partial(_worker_init_fn, base_seed=int(generator.initial_seed()))
    prefetch_factor = 2
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        generator=generator,
        prefetch_factor=prefetch_factor,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=prefetch_factor,
    )
    return train_loader, val_loader


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = torch.load(f) if args.config.endswith(".pt") else None
    # Use yaml for config
    if cfg is None:
        import yaml

        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    seed = int(args.seed)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 加速: 让 cuDNN 选更快的卷积实现
    torch.backends.cudnn.benchmark = True

    # RNG generator for DataLoader
    g = torch.Generator()
    g.manual_seed(seed)

    ds_cfg: Dict = cfg["dataset"]
    model_cfg: Dict = cfg.get("model", {})
    # 默认使用 224x224 的 ImageNet 预训练权重，避免 384x384 SWAG 权重导致的尺寸不匹配。
    weights_name = model_cfg.get("weights", "DEFAULT")
    weights = getattr(ViT_B_16_Weights, weights_name, ViT_B_16_Weights.DEFAULT)
    # torchvision ViT 的位置编码长度与 image_size 绑定，不支持任意缩放。
    # 支持通过插值位置编码的方式使用更小的尺寸（如 192），以加速训练。
    target_image_size = ds_cfg.get("image_size", weights.transforms().crop_size[0])
    pretrained_image_size = weights.transforms().crop_size[0]

    train_loader, val_loader = build_loaders(
        root=ds_cfg["root"],
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
        image_size=target_image_size,
        generator=g,
    )

    num_classes = len(train_loader.dataset.classes)
    model = vit_b_16(weights=weights)
    # 如果目标尺寸与预训练尺寸不一致，插值位置编码并更新 image_size。
    if target_image_size != pretrained_image_size:
        print(f"[TrainViT] interpolate pos_embed for image_size {target_image_size} (pretrained {pretrained_image_size})")
        patch_size = model.conv_proj.kernel_size[0]
        new_grid = target_image_size // patch_size
        pos_embed = model.encoder.pos_embedding  # [1, 1+N, C]
        cls_tok, patch_tok = pos_embed[:, :1], pos_embed[:, 1:]
        old_grid = int((patch_tok.shape[1]) ** 0.5)
        patch_tok = patch_tok.reshape(1, old_grid, old_grid, -1).permute(0, 3, 1, 2)
        patch_tok = F.interpolate(patch_tok, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
        patch_tok = patch_tok.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, -1)
        new_pos = torch.cat([cls_tok, patch_tok], dim=1)
        model.encoder.pos_embedding = torch.nn.Parameter(new_pos)
        model.image_size = target_image_size
    in_feat = model.heads.head.in_features
    model.heads.head = nn.Linear(in_feat, num_classes)
    model.to(device)

    train_cfg: Dict = cfg["training"]
    epochs = int(train_cfg["epochs"])
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg.get("weight_decay", 0.05))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
    use_amp = bool(train_cfg.get("use_amp", True))

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # 新 API，消除未来弃用警告
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_steps = epochs * len(train_loader)
    warmup_steps = int(warmup_ratio * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = nn.CrossEntropyLoss()

    exp_cfg: Dict = cfg["experiment"]
    out_dir = args.out_dir or os.path.join(exp_cfg["output_dir"], f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"seed{seed}")

    best_acc = -1.0
    best_path = os.path.join(out_dir, _ckpt_name(seed))
    last_path = os.path.join(out_dir, "last.pth")

    # Sanity checks
    print(f"[TrainViT] torch.initial_seed={torch.initial_seed()}")
    first_batch = next(iter(train_loader))
    first_labels = first_batch[1][:16].tolist()
    print(f"[TrainViT] first 16 labels: {first_labels}")
    # 兼容不同 torchvision 版本的 patch_embed/conv_proj 命名
    if hasattr(model, "conv_proj"):
        patch_sum = model.conv_proj.weight.sum().item()
    elif hasattr(model, "encoder") and hasattr(model.encoder, "conv_proj"):
        patch_sum = model.encoder.conv_proj.weight.sum().item()
    else:
        patch_sum = float(model.heads.head.weight.sum().item())
    print(f"[TrainViT] patch_embed.weight.sum={patch_sum:.6f}")

    global_step = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            total_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # val
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(imgs)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += imgs.size(0)
        val_acc = correct / total if total > 0 else 0.0

        log_item = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        print(log_item)
        logger.log(log_item)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "val_acc": val_acc, "seed": seed},
                best_path,
            )
            print(f"[Checkpoint] Saved new best to {best_path}")
            logger.log({"event": "save_best", "path": best_path, "epoch": epoch, "val_acc": val_acc})
        torch.save(
            {"state_dict": model.state_dict(), "epoch": epoch, "val_acc": val_acc, "seed": seed},
            last_path,
        )

    # Reload best to verify and emit required log line.
    _ = torch.load(best_path, map_location="cpu")
    print(f"[Checkpoint] Loaded checkpoint: {best_path}")
    logger.log({"event": "loaded_checkpoint", "path": best_path})

    print(f"[TrainViT] Done. Best val_acc={best_acc:.4f}. Checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
