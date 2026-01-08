# experiments/exp_ablation_backdoor_cifar.py

import argparse
import os

import yaml
import torch
import torch.nn.functional as F

from hsf.models.vision import create_model
from hsf.data.cifar import get_cifar_loaders
from hsf.attacks.backdoor import poison_batch, add_trigger
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, train_one_epoch, evaluate
from hsf.utils.metrics import asr as asr_metric
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler
from hsf.defense.hsf_core import HSFDefense


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ablation_backdoor_cifar_resnet18.yaml",
    )
    parser.add_argument(
        "--variants",
        type=str,
        nargs="*",
        default=None,
        help="可选：覆盖配置中的 ablation.variants 列表",
    )
    return parser.parse_args()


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
        batch_asr = asr_metric(logits, y_target, target_label)
        bs = y.size(0)

        total += batch_asr * bs
        total_n += bs

    if total_n == 0:
        return 0.0
    return float(total / total_n)


def run_single_variant(base_cfg: dict, variant: str):
    """
    在同一 config 下跑一个 HSF 变体（full / global_reject / global_repair / random_boundary），
    返回该变体的最终 (val_acc, asr)。
    """
    # 深拷贝配置，避免原地修改
    cfg = yaml.safe_load(yaml.dump(base_cfg))

    exp_cfg = cfg["experiment"]
    exp_name = exp_cfg["name"] + f"_{variant}"
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_name)

    print(f"[Ablation] variant={variant}")

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------------------------------------------
    # 数据 & 模型 & 优化器
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 攻击：BadNets
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 防御：构造 HSFDefense (不同 variant 不同 mode)
    # ----------------------------------------------------------
    def_cfg = cfg["defense"]
    assert def_cfg.get("base_type", "hsf") == "hsf"

    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]

    mode = variant.lower()
    random_boundary_seed = cfg.get("seed", 42) if mode == "random_boundary" else None
    inertia_cfg = def_cfg.get("inertia", {})
    enforce_interval = int(def_cfg.get("enforce_interval", 1) or 1)
    energy_backend = str(energy_cfg.get("backend", "gmm")).lower().strip()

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
        enforce_interval=enforce_interval,
        energy_backend=energy_backend,
        stats_collect_interval=online_cfg.get("stats_collect_interval", 10),
    )

    # 1) SSP 边界初始化（与 full 模式同一套算法）
    hsf.initialize_boundary(
        train_loader,
        num_batches=boundary_cfg["num_init_batches"],
    )

    # 2) 拟合能量模型 / 原型（按 backend 选择 stats 或 gmm）
    fit_batches = int(energy_cfg.get("num_init_batches", boundary_cfg["num_init_batches"]))
    hsf.fit_from_loader(train_loader, num_batches=fit_batches)

    # ----------------------------------------------------------
    # 训练循环
    # ----------------------------------------------------------
    final_val_acc = None
    final_asr = None

    for epoch in range(train_cfg["epochs"]):
        with EpochProfiler() as prof:
            train_metrics = train_one_epoch(
                model,
                train_loader,
                device,
                optimizer,
                hsf=hsf,
                batch_transform=batch_transform,
                grad_attack=None,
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
            "variant": variant,
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "asr": asr_val,
            "epoch_time_sec": prof.wall_time,
            "max_gpu_mem_mb": (
                prof.max_mem_bytes / (1024.0 * 1024.0)
                if prof.max_mem_bytes is not None
                else None
            ),
        }
        print(metrics)
        logger.log(metrics)

        final_val_acc = val_metrics["acc"]
        final_asr = asr_val

    return final_val_acc, final_asr


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file {args.config} is empty or invalid YAML")

    variants = args.variants or cfg.get("ablation", {}).get(
        "variants",
        ["full", "global_reject", "global_repair", "random_boundary"],
    )

    summary = []
    for v in variants:
        acc, a = run_single_variant(cfg, v)
        summary.append((v, acc, a))

    print("===== Ablation Summary (variant, val_acc, asr) =====")
    for v, acc, a in summary:
        print(f"{v:16s}  val_acc={acc:.4f}  asr={a:.4f}")


if __name__ == "__main__":
    main()
