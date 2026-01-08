# experiments/exp_gradpoison_cifar_nodefense.py

import argparse
import os

import torch
import yaml

from hsf.attacks.grad_poison import build_grad_attack_from_config
from hsf.data.cifar import get_cifar_loaders
from hsf.models.vision import create_model
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, evaluate, train_one_epoch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gradpoison_cifar_resnet18_nodefense.yaml",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override seed (otherwise use config.seed)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42) if args.seed is None else args.seed
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_cfg = cfg["dataset"]
    train_loader, test_loader = get_cifar_loaders(
        ds_cfg["name"],
        ds_cfg["root"],
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
    )

    model_cfg = cfg["model"]
    model = create_model(model_cfg["name"], model_cfg["num_classes"]).to(device)

    train_cfg = cfg["training"]
    optimizer, scheduler = create_optimizer(model, train_cfg)
    total_epochs = train_cfg["epochs"]

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_cfg["name"])

    atk_cfg = cfg["attack"]
    grad_attack = build_grad_attack_from_config(atk_cfg)

    for epoch in range(total_epochs):
        print(f"[Epoch {epoch+1}/{total_epochs}] training (grad poison baseline)...", flush=True)
        with EpochProfiler() as prof:
            train_metrics = train_one_epoch(
                model,
                train_loader,
                device,
                optimizer,
                hsf=None,
                batch_transform=None,
                grad_attack=grad_attack,
            )

        val_metrics = evaluate(model, test_loader, device)

        if scheduler is not None:
            scheduler.step()

        metrics = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],  # MTA
            "epoch_time_sec": prof.wall_time,
            "max_gpu_mem_mb": (
                prof.max_mem_bytes / (1024.0 * 1024.0)
                if prof.max_mem_bytes is not None
                else None
            ),
            "seed": seed,
        }
        print(metrics)
        logger.log(metrics)


if __name__ == "__main__":
    main()
