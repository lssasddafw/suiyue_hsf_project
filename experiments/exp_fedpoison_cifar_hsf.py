# experiments/exp_fedpoison_cifar_hsf.py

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
from hsf.attacks.backdoor import add_trigger, poison_batch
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
        default="configs/fedpoison_cifar_resnet18_hsf.yaml",
    )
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
    """
    在单个 client 的数据上做若干 local_epochs 的 SGD 训练。
    返回更新后的 client_model 和该 client 的样本数。
    """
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


def set_model_grads_from_vec(model: nn.Module, delta_vec: torch.Tensor) -> None:
    """
    把展平的 update 向量写入 model.grad（按参数顺序），
    让 HSF 把它当作一轮“梯度”来处理。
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
    """
    将当前 model.grad 展平为向量（与 flatten_model_params 的顺序一致）。
    """
    grads = []
    for p in model.parameters():
        if p.grad is None:
            grads.append(torch.zeros_like(p.data).view(-1))
        else:
            grads.append(p.grad.detach().cpu().view(-1))
    return torch.cat(grads, dim=0)


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file {args.config} is empty or invalid YAML")

    # Optional quick mode for debugging/perf sanity checks
    # Set HSF_FAST_FED=1 in env to aggressively reduce workload.
    if os.environ.get("HSF_FAST_FED", "0") == "1":
        cfg["federated"]["global_rounds"] = min(cfg["federated"]["global_rounds"], 5)
        cfg["federated"]["clients_per_round"] = min(cfg["federated"]["clients_per_round"], 2)
        cfg["federated"]["local_epochs"] = min(cfg["federated"]["local_epochs"], 1)
        cfg["dataset"]["batch_size"] = min(cfg["dataset"]["batch_size"], 64)
        # Also shrink SSP init cost
        cfg["defense"]["boundary"]["num_init_batches"] = min(
            cfg["defense"]["boundary"]["num_init_batches"], 2
        )
        print("[FED-HSF] HSF_FAST_FED=1 -> using reduced rounds/clients/epochs for speed.", flush=True)

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_cfg["name"])

    # ------------------------------------------------------------------
    # 1. 数据 & Non-IID 划分
    # ------------------------------------------------------------------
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
    torch.random.manual_seed(cfg.get("seed", 42))
    perm = torch.randperm(num_clients).tolist()
    malicious_clients = set(perm[:num_malicious])
    print(f"[FED-HSF] num_clients={num_clients}, malicious={len(malicious_clients)}")

    # ------------------------------------------------------------------
    # 2. 全局模型 & 本地训练超参
    # ------------------------------------------------------------------
    model_cfg = cfg["model"]
    global_model = create_model(model_cfg["name"], model_cfg["num_classes"]).to(device)

    lt_cfg = cfg["local_training"]
    lr_local = float(lt_cfg["lr"])
    momentum_local = float(lt_cfg["momentum"])
    wd_local = float(lt_cfg["weight_decay"])

    # ????
    eval_cfg = cfg["evaluation"]
    target_label = eval_cfg["asr_target_label"]
    trigger_cfg = eval_cfg["trigger"]

    # ????
    atk_cfg = cfg.get("attack", {})
    attack_type = atk_cfg.get("type", "fed_grad_scale")
    do_grad_scale = attack_type in ("fed_grad_scale", "fed_grad_scale_backdoor")
    do_backdoor = attack_type in ("fed_backdoor", "fed_grad_scale_backdoor")
    scale = float(atk_cfg.get("scale", -3.0)) if do_grad_scale else 1.0
    backdoor_cfg = None
    if do_backdoor:
        backdoor_cfg = {
            "poison_ratio": float(atk_cfg.get("poison_ratio", 0.1)),
            "target_label": int(atk_cfg.get("target_label", target_label)),
            "trigger": atk_cfg.get("trigger", trigger_cfg),
        }

    # ------------------------------------------------------------------
    # 3. HSF 离线初始化（在服务器端，用集中式数据做 SSP + benign 拟合）
    # ------------------------------------------------------------------
    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"
    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]

    # 使用 mode="full"：标准 G/S 分层；你要做 ablation 再改
    mode = def_cfg.get("mode", "full")
    random_boundary_seed = cfg.get("seed", 42) if mode == "random_boundary" else None
    inertia_cfg = def_cfg.get("inertia", {})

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

    # 3.1 SSP 边界定位 + G/S 层划分
    benign_loader = DataLoader(
        train_ds,
        batch_size=ds_cfg["batch_size"],
        shuffle=True,
        num_workers=ds_cfg.get("num_workers", 4),
        pin_memory=pin_mem,
    )

    hsf.initialize_boundary(
        benign_loader,
        num_batches=boundary_cfg["num_init_batches"],
    )

    # 3.2 收集 benign 梯度样本（集中式良性更新）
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
        loss = F.cross_entropy(logits, y)
        loss.backward()

        for layer_name, g_vec in hsf.iter_layer_grads():
            benign_grads[layer_name].append(g_vec.copy())

    # 3.3 拟合 per-layer 能量模型 + prototype + 阈值 tau_k
    hsf.fit_benign_distributions(benign_grads)

    # ------------------------------------------------------------------
    # 4. 联邦训练循环：每个 client update 先过 HSF 再 FedAvg
    # ------------------------------------------------------------------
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

                # 4.1 计算 client update: delta = w_client - w_global
                delta_vec = get_delta_vector(global_model, client_model)

                # 4.2 恶意 client 做放大/翻转
                if cid in malicious_clients and do_grad_scale:
                    delta_vec = scale * delta_vec

                # 4.3 用 HSF 把 delta_vec 当作梯度处理：写入 grad -> enforce -> 读回
                global_model.zero_grad(set_to_none=True)
                set_model_grads_from_vec(global_model, delta_vec)
                hsf.enforce()
                sanitized_delta = flatten_model_grads(global_model)

                delta_vecs.append(sanitized_delta)
                weights.append(num_samples)

            # 4.4 FedAvg 聚合（基于 sanitized updates）
            total_weight = float(sum(weights))
            agg_delta = torch.zeros_like(delta_vecs[0])
            for dv, w in zip(delta_vecs, weights):
                agg_delta += (float(w) / total_weight) * dv

            apply_delta_vector(global_model, agg_delta, scale=1.0)

        # 评估：干净准确率 + ASR
        val_acc = evaluate_global_model(global_model, test_loader, device)
        asr_val = evaluate_asr(global_model, test_loader, device, target_label, trigger_cfg)

        metrics = {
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
