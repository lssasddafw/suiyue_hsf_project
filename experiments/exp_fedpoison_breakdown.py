# experiments/exp_fedpoison_breakdown.py

import argparse
import os
from typing import Dict, List, Tuple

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
from hsf.attacks.backdoor import add_trigger
from hsf.utils.metrics import asr as asr_metric
from hsf.utils.seed import set_seed
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler
from hsf.defense.hsf_core import HSFDefense


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fedpoison_breakdown_cifar_resnet18.yaml",
    )
    return parser.parse_args()


# ------------------ 通用工具：数据 / 本地训练 / 评估 ------------------ #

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


# ------------------ HSF-FL 相关辅助函数 ------------------ #

def set_model_grads_from_vec(model: nn.Module, delta_vec: torch.Tensor) -> None:
    """
    把展平的 update 向量写入 model.grad，供 HSF 当作“梯度”处理。
    """
    delta_vec = delta_vec.detach().cpu()
    offset = 0
    for p in model.parameters():
        numel = p.data.numel()
        slice_flat = delta_vec[offset : offset + numel]
        slice_view = slice_flat.view_as(p.data)
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        p.grad.copy_(slice_view.to(p.data.device, dtype=p.data.dtype))
        offset += numel


def flatten_model_grads(model: nn.Module) -> torch.Tensor:
    grads = []
    for p in model.parameters():
        if p.grad is None:
            grads.append(torch.zeros_like(p.data).view(-1))
        else:
            grads.append(p.grad.detach().cpu().view(-1))
    return torch.cat(grads, dim=0)


def build_hsf_defense(
    cfg: dict,
    global_model: nn.Module,
    device: torch.device,
    benign_loader: DataLoader,
):
    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"
    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]
    inertia_cfg = def_cfg.get("inertia", {})

    mode = def_cfg.get("mode", "full")
    random_boundary_seed = cfg.get("seed", 42) if mode == "random_boundary" else None

    hsf = HSFDefense(
        model=global_model,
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

    # SSP 边界 + G/S 划分
    hsf.initialize_boundary(
        benign_loader,
        num_batches=boundary_cfg["num_init_batches"],
    )

    # 收集 benign 梯度样本
    benign_grads = {layer: [] for layer in hsf.layer_param_names.keys()}
    global_model.train()
    benign_iter = iter(benign_loader)

    for _ in range(boundary_cfg["num_init_batches"]):
        try:
            x, y = next(benign_iter)
        except StopIteration:
            benign_iter = iter(benign_loader)
            x, y = next(benign_iter)

        x = x.to(device)
        y = y.to(device)
        global_model.zero_grad(set_to_none=True)
        logits = global_model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()

        for layer_name, g_vec in hsf.iter_layer_grads():
            benign_grads[layer_name].append(g_vec.copy())

    hsf.fit_benign_distributions(benign_grads)
    return hsf


# ------------------ 聚合策略选择 ------------------ #

def aggregate_updates(
    method: str,
    deltas: List[torch.Tensor],
    weights: List[int],
    agg_cfg: dict,
    num_malicious: int,
) -> torch.Tensor:
    method = method.lower()
    if method == "nodefense":
        # 就是 FedAvg
        return fedavg(deltas, weights)
    elif method == "fedavg_hsf":
        # 上层已经用 HSF 清洗过 delta，再做 FedAvg
        return fedavg(deltas, weights)
    elif method == "fedavg":
        return fedavg(deltas, weights)
    elif method == "krum":
        # 估计的恶意 client 数 f
        factor = float(agg_cfg.get("krum_num_adv_factor", 1.0))
        f = max(1, int(round(factor * num_malicious)))
        return krum(deltas, num_adv=f)
    elif method == "trimmed_mean":
        alpha = float(agg_cfg["trimmed_mean_frac"])
        return trimmed_mean(deltas, trim_frac=alpha)
    elif method == "median":
        return coordinate_median(deltas)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")


# ------------------ 单个设置运行：某个恶意比例 + 某个 method ------------------ #

def run_single_setting(
    base_cfg: dict,
    malicious_frac: float,
    method: str,
    train_ds,
    test_ds,
):
    """
    在给定恶意比例 malicious_frac 和聚合方法 method 下跑一轮完整的 FL 实验。
    返回该组合的 final (val_acc, asr)。
    """
    cfg = yaml.safe_load(yaml.dump(base_cfg))  # deep copy

    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    exp_name = f"{exp_cfg['name']}_m{malicious_frac:.2f}_{method}"
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_name)

    # 联邦配置
    fed_cfg = cfg["federated"]
    num_clients = fed_cfg["num_clients"]
    clients_per_round = fed_cfg["clients_per_round"]
    local_epochs = fed_cfg["local_epochs"]
    noniid_alpha = fed_cfg["noniid_alpha"]
    global_rounds = fed_cfg["global_rounds"]

    # Non-IID 划分（所有 setting 共享同一划分没有必要，直接每次重划）
    labels = train_ds.targets if hasattr(train_ds, "targets") else train_ds.labels
    partition = noniid_dirichlet_partition(
        labels=labels,
        num_clients=num_clients,
        alpha=noniid_alpha,
        min_size=10,
    )

    ds_cfg = cfg["dataset"]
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

    # 恶意 client 标记
    num_malicious = int(malicious_frac * num_clients)
    torch.random.manual_seed(seed)
    perm = torch.randperm(num_clients).tolist()
    malicious_clients = set(perm[:num_malicious])

    print(
        f"[FED-BREAKDOWN] method={method}, malicious_frac={malicious_frac}, "
        f"num_malicious={num_malicious}"
    )

    # 全局模型
    model_cfg = cfg["model"]
    global_model = create_model(
        model_cfg["name"], model_cfg["num_classes"]
    ).to(device)

    # 本地训练超参
    lt_cfg = cfg["local_training"]
    lr_local = float(lt_cfg["lr"])
    momentum_local = float(lt_cfg["momentum"])
    wd_local = float(lt_cfg["weight_decay"])

    # 攻击配置
    atk_cfg = cfg["attack"]
    assert atk_cfg["type"] == "fed_grad_scale"
    scale = float(atk_cfg["scale"])

    # 评估配置
    eval_cfg = cfg["evaluation"]
    target_label = eval_cfg["asr_target_label"]
    trigger_cfg = eval_cfg["trigger"]

    # 如果 method 用到 HSF，则先离线初始化
    hsf = None
    if method.lower() == "fedavg_hsf":
        benign_loader = DataLoader(
            train_ds,
            batch_size=ds_cfg["batch_size"],
            shuffle=True,
            num_workers=ds_cfg.get("num_workers", 4),
            pin_memory=pin_mem,
        )
        hsf = build_hsf_defense(cfg, global_model, device, benign_loader)

    final_val_acc = None
    final_asr = None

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
                )

                delta_vec = get_delta_vector(global_model, client_model)

                # 恶意 client：放大 / 翻转 update
                if cid in malicious_clients:
                    delta_vec = scale * delta_vec

                # HSF-FedAvg: 对 client update 做分层检测/修复
                if hsf is not None:
                    global_model.zero_grad(set_to_none=True)
                    set_model_grads_from_vec(global_model, delta_vec)
                    hsf.enforce()
                    delta_vec = flatten_model_grads(global_model)

                delta_vecs.append(delta_vec)
                weights.append(num_samples)

            # 聚合
            agg_delta = aggregate_updates(
                method=method,
                deltas=delta_vecs,
                weights=weights,
                agg_cfg=cfg["aggregation"],
                num_malicious=num_malicious,
            )
            apply_delta_vector(global_model, agg_delta, scale=1.0)

        val_acc = evaluate_global_model(global_model, test_loader, device)
        asr_val = evaluate_asr(global_model, test_loader, device, target_label, trigger_cfg)

        metrics = {
            "method": method,
            "malicious_frac": malicious_frac,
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

        final_val_acc = val_acc
        final_asr = asr_val

    return final_val_acc, final_asr


# ------------------ 主函数：扫多种 malicious_frac × 多种 method ------------------ #

def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file {args.config} is empty or invalid YAML")

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 全局数据集（所有 setting 共享同一份 train/test）
    ds_cfg = cfg["dataset"]
    train_ds, test_ds = build_cifar_datasets(ds_cfg["root"])

    fed_cfg = cfg["federated"]
    malicious_fracs = fed_cfg["malicious_fracs"]

    agg_cfg = cfg["aggregation"]
    method_list = agg_cfg["method_list"]

    summary = []

    for m_frac in malicious_fracs:
        for method in method_list:
            acc, a = run_single_setting(
                base_cfg=cfg,
                malicious_frac=m_frac,
                method=method,
                train_ds=train_ds,
                test_ds=test_ds,
            )
            summary.append((m_frac, method, acc, a))

    print("===== Breakdown Summary (malicious_frac, method, val_acc, asr) =====")
    for m_frac, method, acc, a in summary:
        print(
            f"m={m_frac:.2f}, method={method:12s}, "
            f"val_acc={acc:.4f}, asr={a:.4f}"
        )


if __name__ == "__main__":
    main()
