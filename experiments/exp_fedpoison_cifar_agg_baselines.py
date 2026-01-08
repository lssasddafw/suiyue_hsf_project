# experiments/exp_fedpoison_cifar_agg_baselines.py

import argparse
import os
from typing import Dict, List, Tuple, Optional

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

from hsf.models.vision import create_model
from hsf.federated.partition import noniid_dirichlet_partition
from hsf.federated.utils import (
    clone_model,
    get_delta_vector,
    apply_delta_vector,
)
from hsf.federated.aggregation import (
    fedavg,
    krum,
    trimmed_mean,
    coordinate_median,
)
from hsf.attacks.backdoor import add_trigger, poison_batch
from hsf.utils.metrics import asr as asr_metric
from hsf.utils.seed import set_seed
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fedpoison_cifar_resnet18_agg.yaml",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override seed in config")
    parser.add_argument("--run_name", type=str, default=None, help="Optional run name suffix")
    return parser.parse_args()


def build_cifar_datasets(root: str):
    transform_train = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    transform_test = T.Compose(
        [
            T.ToTensor(),
        ]
    )
    train_ds = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform_train
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=root, train=False, download=True, transform=transform_test
    )
    return train_ds, test_ds


def build_client_loaders(
    train_ds,
    partition: Dict[int, List[int]],
    batch_size: int,
    num_workers: int,
    pin_memory: bool = False,
) -> Dict[int, DataLoader]:
    client_loaders = {}
    for cid, idxs in partition.items():
        subset = Subset(train_ds, idxs)
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,  # avoid BN crashes on tiny final batches
        )
        client_loaders[cid] = loader
    return client_loaders


def local_train_one_client(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    lr: float,
    momentum: float,
    weight_decay: float,
    local_epochs: int,
    is_malicious: bool = False,
    backdoor_cfg: Optional[dict] = None,
) -> Tuple[nn.Module, int]:
    client_model = clone_model(model).to(device)
    client_model.train()
    optimizer = torch.optim.SGD(
        client_model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    num_samples = 0
    for _ in range(local_epochs):
        for x, y in dataloader:
            if x.size(0) < 2:
                continue
            if backdoor_cfg is not None and is_malicious:
                x, y = poison_batch(
                    x,
                    y,
                    poison_ratio=backdoor_cfg["poison_ratio"],
                    target_label=backdoor_cfg["target_label"],
                    pattern=backdoor_cfg["trigger"]["pattern"],
                    size=backdoor_cfg["trigger"]["size"],
                    value=backdoor_cfg["trigger"]["value"],
                )
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = client_model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            num_samples += y.size(0)

    return client_model, num_samples


@torch.no_grad()
def evaluate_global_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    total_n = 0
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        total += (pred == y).float().sum().item()
        total_n += y.size(0)
    if total_n == 0:
        return 0.0
    return total / total_n


@torch.no_grad()
def evaluate_asr(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    target_label: int,
    trigger_cfg: dict,
) -> float:
    model.eval()
    total = 0.0
    total_n = 0
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        x_trig = add_trigger(
            x,
            pattern=trigger_cfg["pattern"],
            size=trigger_cfg["size"],
            value=trigger_cfg["value"],
        )
        y_target = torch.full_like(y, fill_value=target_label)
        logits = model(x_trig)
        batch_asr = asr_metric(logits, y_target, target_label)
        bs = y.size(0)
        total += batch_asr * bs
        total_n += bs
    if total_n == 0:
        return 0.0
    return total / total_n


def aggregate_updates(
    method: str,
    deltas: List[torch.Tensor],
    weights: List[int],
    agg_cfg: dict,
) -> torch.Tensor:
    method = method.lower()
    if method == "fedavg":
        return fedavg(deltas, weights)
    elif method == "krum":
        f = int(agg_cfg["krum_num_adv"])
        return krum(deltas, num_adv=f)
    elif method == "trimmed_mean":
        alpha = float(agg_cfg["trimmed_mean_frac"])
        return trimmed_mean(deltas, trim_frac=alpha)
    elif method == "median":
        return coordinate_median(deltas)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")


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

    agg_cfg = cfg["aggregation"]
    method_list = agg_cfg["method_list"]

    # 数据 & Non-IID 划分
    ds_cfg = cfg["dataset"]
    train_ds, test_ds = build_cifar_datasets(ds_cfg["root"])

    fed_cfg = cfg["federated"]
    num_clients = fed_cfg["num_clients"]
    clients_per_round = fed_cfg["clients_per_round"]
    local_epochs = fed_cfg["local_epochs"]
    noniid_alpha = fed_cfg["noniid_alpha"]
    malicious_frac = fed_cfg["malicious_frac"]
    global_rounds = fed_cfg["global_rounds"]

    labels = train_ds.targets if hasattr(train_ds, "targets") else train_ds.labels
    partition = noniid_dirichlet_partition(
        labels=labels,
        num_clients=num_clients,
        alpha=noniid_alpha,
        min_size=10,
    )

    client_loaders = build_client_loaders(
        train_ds,
        partition,
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
        pin_memory=pin_mem,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=ds_cfg["batch_size"],
        shuffle=False,
        num_workers=ds_cfg.get("num_workers", 4),
        pin_memory=pin_mem,
    )

    # 标记恶意 client
    num_malicious = int(malicious_frac * num_clients)
    all_client_ids = list(range(num_clients))
    torch.random.manual_seed(seed)
    perm = torch.randperm(num_clients).tolist()
    malicious_clients = set(perm[:num_malicious])
    print(f"[FED] num_clients={num_clients}, malicious={len(malicious_clients)}")

    # 攻击配置
    atk_cfg = cfg.get("attack", {})
    attack_type = atk_cfg.get("type", "fed_grad_scale")
    do_grad_scale = attack_type in ("fed_grad_scale", "fed_grad_scale_backdoor")
    do_backdoor = attack_type in ("fed_backdoor", "fed_grad_scale_backdoor")
    scale = float(atk_cfg.get("scale", -3.0)) if do_grad_scale else 1.0
    backdoor_cfg = None

    # 评估配置
    eval_cfg = cfg["evaluation"]
    target_label = eval_cfg["asr_target_label"]
    trigger_cfg = eval_cfg["trigger"]
    if do_backdoor:
        backdoor_cfg = {
            "poison_ratio": float(atk_cfg.get("poison_ratio", 0.1)),
            "target_label": int(atk_cfg.get("target_label", target_label)),
            "trigger": atk_cfg.get("trigger", trigger_cfg),
        }

    # 本地训练超参
    lt_cfg = cfg["local_training"]
    lr_local = float(lt_cfg["lr"])
    momentum_local = float(lt_cfg["momentum"])
    wd_local = float(lt_cfg["weight_decay"])

    # 对每个聚合方法分别跑一遍
    for method in method_list:
        prefix = f"{exp_cfg['name']}_{method}"
        if args.run_name:
            prefix = f"{prefix}_{args.run_name}"
        else:
            prefix = f"{prefix}_seed{seed}"
        logger = ExperimentLogger(base_dir=out_dir, prefix=prefix)

        # 初始化全局模型
        model_cfg = cfg["model"]
        global_model = create_model(
            model_cfg["name"], model_cfg["num_classes"]
        ).to(device)

        print(f"[FED][{method}] Start training")

        for rnd in range(global_rounds):
            with EpochProfiler() as prof:
                selected = torch.randperm(num_clients)[:clients_per_round].tolist()

                delta_vecs = []
                weights = []

                for cid in selected:
                    loader = client_loaders[cid]
                client_model, num_samples = local_train_one_client(
                    model=global_model,
                    dataloader=loader,
                    device=device,
                    lr=lr_local,
                    momentum=momentum_local,
                    weight_decay=wd_local,
                    local_epochs=local_epochs,
                    is_malicious=(cid in malicious_clients),
                    backdoor_cfg=backdoor_cfg,
                )

                delta_vec = get_delta_vector(global_model, client_model)
                if cid in malicious_clients and do_grad_scale:
                    delta_vec = scale * delta_vec

                    delta_vecs.append(delta_vec)
                    weights.append(num_samples)

                agg_delta = aggregate_updates(method, delta_vecs, weights, agg_cfg)
                apply_delta_vector(global_model, agg_delta, scale=1.0)

            val_acc = evaluate_global_model(global_model, test_loader, device)
            asr_val = evaluate_asr(global_model, test_loader, device, target_label, trigger_cfg)

            metrics = {
                "method": method,
                "round": rnd,
                "val_acc": val_acc,
                "asr": asr_val,
                "round_time_sec": prof.wall_time,
                "max_gpu_mem_mb": (
                    prof.max_mem_bytes / (1024.0 * 1024.0)
                    if prof.max_mem_bytes is not None
                    else None
                ),
            }
            print(metrics)
            logger.log(metrics)


if __name__ == "__main__":
    main()
