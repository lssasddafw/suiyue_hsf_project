# experiments/train_clean_cifar.py
#
# Clean training for CIFAR-10/100 (ResNet/VGG). Saves best/last checkpoints per seed.
# Seed control: random/np/torch/cuda + DataLoader generator + worker_init_fn.

import argparse
import os
import random
from typing import Dict
from functools import partial

import numpy as np
import torch
import yaml

from hsf.models.vision import create_model
from hsf.data.cifar import get_cifar_loaders
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, train_one_epoch, evaluate
from hsf.utils.logging import ExperimentLogger


def _ckpt_name(model_name: str, dataset_name: str, seed: int) -> str:
    key = (model_name.lower(), dataset_name.lower())
    mapping = {
        ("resnet18", "cifar10"): f"ckpt_resnet18_cifar10_seed{seed}.pth",
        ("vgg16", "cifar100"): f"ckpt_vgg16_cifar100_seed{seed}.pth",
    }
    return mapping.get(key, f"ckpt_{model_name.lower()}_{dataset_name.lower()}_seed{seed}.pth")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean training on CIFAR-10/100")
    p.add_argument("--config", type=str, default="configs/clean_cifar10_resnet18.yaml")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out_dir", type=str, default=None, help="Override output dir; default from config")
    return p.parse_args()


def _worker_init_fn(worker_id: int, base_seed: int) -> None:
    s = base_seed + worker_id
    random.seed(s)
    np.random.seed(s)


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_cfg: Dict = cfg["dataset"]
    g = torch.Generator()
    g.manual_seed(seed)
    worker_init_fn = partial(_worker_init_fn, base_seed=seed)
    train_loader, val_loader = get_cifar_loaders(
        name=ds_cfg["name"],
        root=ds_cfg["root"],
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
        shuffle_train=True,
        generator=g,
        worker_init_fn=worker_init_fn,
    )

    model_cfg = cfg["model"]
    model = create_model(model_cfg["name"], model_cfg["num_classes"]).to(device)

    train_cfg = cfg["training"]
    optimizer, scheduler = create_optimizer(model, train_cfg)

    exp_cfg = cfg["experiment"]
    out_dir = args.out_dir or os.path.join(exp_cfg["output_dir"], f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"seed{seed}")

    best_acc = -1.0
    ckpt_name = _ckpt_name(model_cfg["name"], ds_cfg["name"], seed)
    best_path = os.path.join(out_dir, ckpt_name)
    last_path = os.path.join(out_dir, "last.pth")

    epochs = int(train_cfg["epochs"])
    for epoch in range(epochs):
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

        val_acc = val_metrics["acc"]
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

        log_item = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_acc,
            "best_acc": best_acc,
        }
        print(log_item)
        logger.log(log_item)

    # Reload best to verify readability and emit a clear log line.
    _ = torch.load(best_path, map_location="cpu")
    print(f"[Checkpoint] Loaded checkpoint: {best_path}")
    logger.log({"event": "loaded_checkpoint", "path": best_path})


if __name__ == "__main__":
    main()
