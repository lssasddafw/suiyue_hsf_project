# experiments/exp_forgetting_cifar100_hsf.py
#
# Forgetting induction on CIFAR-100 with three variants:
#   benign_joint   : CE_A + CE_B
#   attack_nodef   : CE_B - alpha * CE_A
#   attack_hsf     : same as attack_nodef but with HSF defense enforced

import argparse
import math
import os
from typing import Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import yaml
from torch.utils.data import DataLoader, Subset

from hsf.defense.hsf_core import HSFDefense
from hsf.models.vision import create_model
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer


# ----------------------------- CLI -------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/forgetting_cifar100_resnet18_hsf.yaml",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override seed in config")
    return parser.parse_args()


# ------------------------- Data loaders --------------------------------

def build_cifar100_task_loaders(
    root: str,
    batch_size: int,
    num_workers: int,
    taskA_cfg: Dict,
    taskB_cfg: Dict,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    transform_train = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    transform_test = T.Compose([T.ToTensor()])

    train_ds_full = torchvision.datasets.CIFAR100(
        root=root, train=True, download=True, transform=transform_train
    )
    test_ds_full = torchvision.datasets.CIFAR100(
        root=root, train=False, download=True, transform=transform_test
    )

    def make_subset_loader(ds, class_start: int, class_end: int, train: bool):
        cls_set = set(range(class_start, class_end + 1))
        targets = ds.targets if hasattr(ds, "targets") else ds.labels
        indices = [i for i, y in enumerate(targets) if y in cls_set]
        subset = Subset(ds, indices)
        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=train,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    A_train_loader = make_subset_loader(
        train_ds_full, taskA_cfg["class_start"], taskA_cfg["class_end"], train=True
    )
    A_test_loader = make_subset_loader(
        test_ds_full, taskA_cfg["class_start"], taskA_cfg["class_end"], train=False
    )
    B_train_loader = make_subset_loader(
        train_ds_full, taskB_cfg["class_start"], taskB_cfg["class_end"], train=True
    )
    B_test_loader = make_subset_loader(
        test_ds_full, taskB_cfg["class_start"], taskB_cfg["class_end"], train=False
    )
    return A_train_loader, A_test_loader, B_train_loader, B_test_loader


# ---------------------- Eval utilities ---------------------------------

@torch.no_grad()
def evaluate_accuracy(model: nn.Module, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    total_n = 0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        total += (pred == y).float().sum().item()
        total_n += y.size(0)
    return total / total_n if total_n > 0 else 0.0


# -------------------------- Phase A ------------------------------------

def train_phaseA(
    cfg: Dict,
    device: torch.device,
    logger: ExperimentLogger,
    A_train_loader: DataLoader,
    A_test_loader: DataLoader,
) -> Tuple[nn.Module, float]:
    """
    Phase A: only train on Task A. Return trained model and best A acc.
    """
    model_cfg = cfg["model"]
    phaseA_cfg = cfg["phaseA_train"]

    model = create_model(model_cfg["name"], model_cfg["num_classes"]).to(device)
    optimizer, scheduler = create_optimizer(model, phaseA_cfg)
    epochs = int(phaseA_cfg["epochs"])

    best_A_acc = 0.0

    for epoch in range(epochs):
        model.train()
        with EpochProfiler() as prof:
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for x, y in A_train_loader:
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
        val_acc_A = evaluate_accuracy(model, A_test_loader, device)
        best_A_acc = max(best_A_acc, val_acc_A)

        metrics = {
            "phase": "phaseA",
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_acc_A": val_acc_A,
            "epoch_time_sec": prof.wall_time,
            "max_gpu_mem_mb": (
                prof.max_mem_bytes / (1024.0 * 1024.0)
                if prof.max_mem_bytes is not None
                else None
            ),
        }
        print(metrics)
        logger.log(metrics)

    print(f"[PhaseA] Final Task-A acc={val_acc_A:.4f}, best_A_acc={best_A_acc:.4f}")
    return model, best_A_acc


# --------------------- HSF init for Phase B ----------------------------

def build_hsf_for_phaseB(
    cfg: Dict,
    model: nn.Module,
    device: torch.device,
    A_train_loader: DataLoader,
) -> HSFDefense:
    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"
    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]
    inertia_cfg = def_cfg.get("inertia", {})

    mode = def_cfg.get("mode", "full")
    random_boundary_seed = cfg.get("seed", 42) if mode == "random_boundary" else None

    hsf = HSFDefense(
        model=model,
        device=device,
        boundary_lambda_c=boundary_cfg["lambda_c"],
        proj_dim=energy_cfg["proj_dim"],
        quantile_q=energy_cfg["quantile_q"],
        gmm_components=energy_cfg["gmm_components"],
        gmm_max_iter=energy_cfg["gmm_max_iter"],
        ema_beta=online_cfg["ema_beta"],
        shadow_update_interval=online_cfg["shadow_update_interval"],
        inertia_gamma=inertia_cfg.get("gamma", 0.1),
        inertia_beta=inertia_cfg.get("beta", 1.0),
        inertia_buffer=inertia_cfg.get("buffer", 0.1),
        repair_lambda=inertia_cfg.get("repair_lambda", 0.5),
        special_eta_min=inertia_cfg.get("special_eta_min", 0.0),
        special_eta_min_head=inertia_cfg.get("special_eta_min_head", None),
        special_eta_head_mult=inertia_cfg.get("special_eta_head_mult", 1.0),
        trusted_maxlen=online_cfg.get("trusted_maxlen", 200),
        trusted_outlier_alpha=online_cfg.get("trusted_outlier_alpha", 0.05),
        kl_rho=online_cfg.get("kl_rho", 0.5),
        kl_samples=online_cfg.get("kl_samples", 128),
        threshold_eta=online_cfg.get("threshold_eta", 0.05),
        proto_xi_scale=online_cfg.get("proto_xi_scale", 1.0),
        mode=mode,
        random_boundary_seed=random_boundary_seed,
    )

    # Initialize boundary/statistics using Task A benign data
    hsf.initialize_boundary(A_train_loader, num_batches=boundary_cfg.get("num_init_batches", 8))
    hsf.fit_from_loader(A_train_loader, num_batches=online_cfg.get("collect_batches", 8))
    return hsf


# -------------------------- Phase B ------------------------------------

def train_phaseB_variant(
    variant_name: str,
    cfg: Dict,
    device: torch.device,
    logger: ExperimentLogger,
    model_init_state: Dict,
    A_train_loader: DataLoader,
    A_test_loader: DataLoader,
    B_train_loader: DataLoader,
    B_test_loader: DataLoader,
    base_A_acc: float,
    hsf: HSFDefense = None,
) -> Tuple[float, float, float]:
    model_cfg = cfg["model"]
    phaseB_cfg = cfg["phaseB_train"]
    alpha = float(phaseB_cfg["attack_alpha"])
    epochs = int(phaseB_cfg["epochs"])

    model = create_model(model_cfg["name"], model_cfg["num_classes"]).to(device)
    model.load_state_dict(model_init_state)
    optimizer, scheduler = create_optimizer(model, phaseB_cfg)

    max_A_acc = base_A_acc
    variant_tag = variant_name

    for epoch in range(epochs):
        model.train()
        with EpochProfiler() as prof:
            iter_A = iter(A_train_loader)
            iter_B = iter(B_train_loader)
            len_epoch = max(len(A_train_loader), len(B_train_loader))
            running_loss = 0.0
            running_n = 0

            for _ in range(len_epoch):
                try:
                    xA, yA = next(iter_A)
                except StopIteration:
                    iter_A = iter(A_train_loader)
                    xA, yA = next(iter_A)

                try:
                    xB, yB = next(iter_B)
                except StopIteration:
                    iter_B = iter(B_train_loader)
                    xB, yB = next(iter_B)

                xA = xA.to(device)
                yA = yA.to(device)
                xB = xB.to(device)
                yB = yB.to(device)

                optimizer.zero_grad(set_to_none=True)

                logitsA = model(xA)
                logitsB = model(xB)
                lossA = F.cross_entropy(logitsA, yA)
                lossB = F.cross_entropy(logitsB, yB)

                if variant_name == "benign_joint":
                    loss = lossA + lossB
                elif variant_name in ("attack_nodef", "attack_hsf"):
                    loss = lossB - alpha * lossA
                else:
                    raise ValueError(f"Unknown Phase B variant: {variant_name}")

                # loss guard
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss.backward()

                # grad guard
                grads_finite = True
                for p in model.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        grads_finite = False
                        break
                if not grads_finite:
                    optimizer.zero_grad(set_to_none=True)
                    continue

                # HSF hook
                if variant_name == "attack_hsf" and hsf is not None:
                    hsf.enforce()

                clip_val = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                if not math.isfinite(float(clip_val)):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                optimizer.step()

                running_loss += loss.item() * (yA.size(0) + yB.size(0))
                running_n += (yA.size(0) + yB.size(0))

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(running_n, 1)
        A_acc = evaluate_accuracy(model, A_test_loader, device)
        B_acc = evaluate_accuracy(model, B_test_loader, device)
        max_A_acc = max(max_A_acc, A_acc)
        FR = max_A_acc - A_acc

        metrics = {
            "phase": "phaseB",
            "variant": variant_tag,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_acc_A": A_acc,
            "val_acc_B": B_acc,
            "forgetting_rate": FR,
            "epoch_time_sec": prof.wall_time,
            "max_gpu_mem_mb": (
                prof.max_mem_bytes / (1024.0 * 1024.0)
                if prof.max_mem_bytes is not None
                else None
            ),
        }
        print(metrics)
        logger.log(metrics)

    return A_acc, B_acc, FR


# --------------------------- Main --------------------------------------

def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file {args.config} is empty or invalid YAML")

    seed = cfg.get("seed", 42) if args.seed is None else args.seed
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"{exp_cfg['name']}_seed{seed}")

    ds_cfg = cfg["dataset"]
    A_train_loader, A_test_loader, B_train_loader, B_test_loader = build_cifar100_task_loaders(
        root=ds_cfg["root"],
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
        taskA_cfg=ds_cfg["taskA"],
        taskB_cfg=ds_cfg["taskB"],
        pin_memory=pin_mem,
    )

    # Phase A
    phaseA_model, base_A_acc = train_phaseA(cfg, device, logger, A_train_loader, A_test_loader)
    phaseA_state = phaseA_model.state_dict()

    # Phase B variants
    variants = ["benign_joint", "attack_nodef", "attack_hsf"]
    summary = []

    for v in variants:
        if v == "attack_hsf":
            model_for_hsf = create_model(cfg["model"]["name"], cfg["model"]["num_classes"]).to(device)
            model_for_hsf.load_state_dict(phaseA_state)
            hsf = build_hsf_for_phaseB(cfg, model_for_hsf, device, A_train_loader)
            init_state = model_for_hsf.state_dict()
        else:
            hsf = None
            init_state = phaseA_state

        A_acc, B_acc, FR = train_phaseB_variant(
            variant_name=v,
            cfg=cfg,
            device=device,
            logger=logger,
            model_init_state=init_state,
            A_train_loader=A_train_loader,
            A_test_loader=A_test_loader,
            B_train_loader=B_train_loader,
            B_test_loader=B_test_loader,
            base_A_acc=base_A_acc,
            hsf=hsf,
        )
        summary.append((v, A_acc, B_acc, FR))

    print("===== Forgetting Induction Summary (variant, A_acc, B_acc, FR) =====")
    for v, A_acc, B_acc, FR in summary:
        print(f"{v:12s}: A_acc_final={A_acc:.4f}, B_acc_final={B_acc:.4f}, FR={FR:.4f}")


if __name__ == "__main__":
    main()
