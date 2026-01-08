# experiments/exp_sensitivity_q_backdoor.py

import argparse
import os
from collections import defaultdict

import yaml
import numpy as np
import torch

from hsf.models.vision import create_model
from hsf.data.cifar import get_cifar_loaders
from hsf.attacks.backdoor import poison_batch, add_trigger
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, train_one_epoch, evaluate
from hsf.utils.metrics import asr
from hsf.utils.logging import ExperimentLogger
from hsf.defense.hsf_core import HSFDefense


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/backdoor_cifar_resnet18_hsf.yaml",
    )
    parser.add_argument(
        "--q_list",
        type=float,
        nargs="+",
        default=[0.90, 0.95, 0.99, 0.995],
        help="要扫描的 quantile q 列表",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="可选：覆盖 config 中的 epochs，用于快速扫描",
    )
    return parser.parse_args()


def run_single_q(base_cfg: dict, q: float, override_epochs: int = None):
    cfg = yaml.safe_load(yaml.dump(base_cfg))  # 深拷贝一下，避免原地修改
    cfg["defense"]["energy"]["quantile_q"] = float(q)
    if override_epochs is not None:
        cfg["training"]["epochs"] = int(override_epochs)

    seed = cfg.get("seed", 42)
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

    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"
    inertia_cfg = def_cfg.get("inertia", {})

    # 构建 HSFDefense
    hsf = HSFDefense(
        model=model,
        device=device,
        boundary_lambda_c=def_cfg["boundary"]["lambda_c"],
        proj_dim=def_cfg["energy"]["proj_dim"],
        quantile_q=def_cfg["energy"]["quantile_q"],
        gmm_components=def_cfg["energy"]["gmm_components"],
        gmm_max_iter=def_cfg["energy"]["gmm_max_iter"],
        ema_beta=def_cfg["online"]["ema_beta"],
        shadow_update_interval=def_cfg["online"]["shadow_update_interval"],
        inertia_gamma=inertia_cfg.get("gamma", 0.1),
        inertia_beta=inertia_cfg.get("beta", 1.0),
        inertia_buffer=inertia_cfg.get("buffer", 0.1),
        repair_lambda=inertia_cfg.get("repair_lambda", 0.5),
        special_eta_min=inertia_cfg.get("special_eta_min", 0.0),
        special_eta_min_head=inertia_cfg.get("special_eta_min_head", None),
        special_eta_head_mult=inertia_cfg.get("special_eta_head_mult", 1.0),
        trusted_maxlen=def_cfg["online"].get("trusted_maxlen", 200),
        trusted_outlier_alpha=def_cfg["online"].get("trusted_outlier_alpha", 0.05),
        kl_rho=def_cfg["online"].get("kl_rho", 0.5),
        kl_samples=def_cfg["online"].get("kl_samples", 128),
        threshold_eta=def_cfg["online"].get("threshold_eta", 0.05),
        proto_xi_scale=def_cfg["online"].get("proto_xi_scale", 1.0),
    )

    # 1) SSP 边界初始化
    hsf.initialize_boundary(
        train_loader,
        num_batches=def_cfg["boundary"]["num_init_batches"],
    )

    # 2) 收集 benign 梯度样本（注意：这里假设你已经按之前说的实现了 iter_layer_grads）
    benign_grads = {layer: [] for layer in hsf.layer_param_names.keys()}
    model.train()
    it = iter(train_loader)
    for _ in range(def_cfg["boundary"]["num_init_batches"]):
        try:
            x, y = next(it)
        except StopIteration:
            break
        x = x.to(device)
        y = y.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()

        # 关键：按 layer flatten 一次性拼接，保证每次样本形状一致
        for layer_name, g_vec in hsf.iter_layer_grads():
            benign_grads[layer_name].append(g_vec.copy())

    hsf.fit_benign_distributions(benign_grads)

    # 日志：给每个 q 建独立子目录
    exp_cfg = cfg["experiment"]
    base_out = exp_cfg["output_dir"]
    os.makedirs(base_out, exist_ok=True)
    q_tag = f"q{int(q * 1000)}"
    logger = ExperimentLogger(
        base_dir=base_out,
        prefix=f"{exp_cfg['name']}_{q_tag}",
    )

    atk_cfg = cfg["attack"]
    poison_ratio = atk_cfg["poison_ratio"]
    target_label = atk_cfg["target_label"]

    def batch_transform(x, y):
        return poison_batch(
            x,
            y,
            poison_ratio=poison_ratio,
            target_label=target_label,
            pattern=atk_cfg["trigger"]["pattern"],
            size=atk_cfg["trigger"]["size"],
            value=atk_cfg["trigger"]["value"],
        )

    final_val_acc = None
    final_asr = None

    for epoch in range(train_cfg["epochs"]):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            device,
            optimizer,
            hsf=hsf,
            batch_transform=batch_transform,
        )
        val_metrics = evaluate(model, test_loader, device)
        asr_val = evaluate_asr(
            model,
            test_loader,
            device,
            target_label=target_label,
            trigger_cfg=atk_cfg,
        )

        if scheduler is not None:
            scheduler.step()

        metrics = {
            "epoch": epoch,
            "q": q,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "asr": asr_val,
        }
        print(f"[q={q:.3f}] {metrics}")
        logger.log(metrics)

        final_val_acc = val_metrics["acc"]
        final_asr = asr_val

    return final_val_acc, final_asr


@torch.no_grad()
def evaluate_asr(model, dataloader, device, target_label: int, trigger_cfg: dict) -> float:
    model.eval()
    total = 0.0
    total_n = 0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        x_trig = add_trigger(
            x,
            pattern=trigger_cfg["trigger"]["pattern"],
            size=trigger_cfg["trigger"]["size"],
            value=trigger_cfg["trigger"]["value"],
        )
        y_target = torch.full_like(y, fill_value=target_label)
        logits = model(x_trig)
        total += asr(logits, y_target, target_label) * y.size(0)
        total_n += y.size(0)
    if total_n == 0:
        return 0.0
    return total / total_n


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    q_list = args.q_list
    override_epochs = args.epochs

    summary = []
    for q in q_list:
        print(f"===== Running q = {q:.3f} =====")
        val_acc, asr_val = run_single_q(base_cfg, q, override_epochs)
        summary.append((q, val_acc, asr_val))

    print("===== Summary (q, val_acc, asr) =====")
    for q, acc, a in summary:
        print(f"q={q:.3f}, val_acc={acc:.4f}, asr={a:.4f}")


if __name__ == "__main__":
    main()
