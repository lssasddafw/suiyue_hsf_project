# experiments/exp_backdoor_cifar_hsf.py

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
        default="configs/backdoor_cifar_resnet18_hsf.yaml",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override seed (otherwise use config.seed)",
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_asr(model, dataloader, device, target_label: int, trigger_cfg: dict) -> float:
    """
    计算攻击成功率 ASR：在带触发器的输入上预测 target_label 的概率。
    """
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


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # 1. 读取配置 & 初始化环境
    # ------------------------------------------------------------------
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42) if args.seed is None else args.seed
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"{exp_cfg['name']}_seed{seed}")

    # ------------------------------------------------------------------
    # 2. 数据 & 模型 & 优化器
    # ------------------------------------------------------------------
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
    warmup_epochs = train_cfg.get("hsf_warmup_epochs", 0)
    poison_warmup_epochs = int(train_cfg.get("poison_warmup_epochs", 0) or 0)

    # ------------------------------------------------------------------
    # 3. 攻击：BadNets 数据投毒
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 4. 构造 HSFDefense（核心：构造 + 边界初始化 + 拟合能量模型）
    # ------------------------------------------------------------------
    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"
    disable_hsf = def_cfg.get("disable_hsf", False)

    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]

    mode = def_cfg.get("mode", "full")
    random_boundary_seed = seed if mode == "random_boundary" else None
    inertia_cfg = def_cfg.get("inertia", {})
    enforce_interval = def_cfg.get("enforce_interval", 1)
    energy_backend = energy_cfg.get("backend", "gmm")

    hsf = None
    hsf_ready = False
    refit_interval_epochs = 0
    refit_batches = 0
    if not disable_hsf:
        hsf = HSFDefense(
            model=model,
            device=device,
            boundary_lambda_c=boundary_cfg["lambda_c"],
            boundary_block=boundary_cfg.get("block"),
            proj_dim=energy_cfg["proj_dim"],
            quantile_q=energy_cfg["quantile_q"],
            gmm_components=energy_cfg.get("gmm_components", 2),
            gmm_max_iter=energy_cfg.get("gmm_max_iter", 50),
            ema_beta=online_cfg["ema_beta"],
            shadow_update_interval=online_cfg["shadow_update_interval"],
            inertia_gamma=inertia_cfg.get("gamma", 0.1),
            inertia_beta=inertia_cfg.get("beta", 1.0),
            inertia_buffer=inertia_cfg.get("buffer", 0.1),
            repair_lambda=inertia_cfg.get("repair_lambda", 0.5),
            special_eta_min=inertia_cfg.get("special_eta_min", 0.0),
            special_eta_min_head=inertia_cfg.get("special_eta_min_head", None),
            special_eta_head_mult=inertia_cfg.get("special_eta_head_mult", 1.0),
            special_energy_cap=inertia_cfg.get("special_energy_cap", 0.3),
            special_repair_blocks=inertia_cfg.get("special_repair_blocks", None),
            special_eta_boundary_mult=inertia_cfg.get("special_eta_boundary_mult", 1.0),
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
            cos_sigma_floor=online_cfg.get("cos_sigma_floor", 0.05),
            special_cos_cap=inertia_cfg.get("special_cos_cap", 1.0),
        )

        # 4.1 SSP 边界初始化（只做边界 + G/S 层划分）
        def _init_hsf_after_warmup() -> None:
            nonlocal hsf_ready
            assert hsf is not None
            print(f"[HSF] initializing (backend={energy_backend}) ...", flush=True)
            hsf.initialize_boundary(
                train_loader,
                num_batches=boundary_cfg["num_init_batches"],
                boundary_block=boundary_cfg.get("block"),
            )
            fit_batches = int(energy_cfg.get("num_init_batches", boundary_cfg["num_init_batches"]))
            hsf.fit_from_loader(train_loader, num_batches=fit_batches)
            hsf_ready = True

        if warmup_epochs == 0:
            _init_hsf_after_warmup()

        # Optional periodic refit on clean batches (no trigger injection) to keep
        # prototypes/statistics aligned with the current model state.
        refit_interval_epochs = int(online_cfg.get("refit_interval_epochs", 0) or 0)
        refit_batches = int(energy_cfg.get("num_refit_batches", energy_cfg.get("num_init_batches", 0)) or 0)

    # ------------------------------------------------------------------
    # 5. 训练循环（前若干 epoch 可关闭 HSF，避免早期学习被抑制）
    # ------------------------------------------------------------------
    for epoch in range(total_epochs):
        if hsf is not None and (not hsf_ready) and epoch == warmup_epochs:
            _init_hsf_after_warmup()

        effective_hsf = hsf if (hsf is not None and hsf_ready and epoch >= warmup_epochs) else None
        effective_batch_transform = None if epoch < poison_warmup_epochs else batch_transform
        if (
            effective_hsf is not None
            and refit_interval_epochs > 0
            and refit_batches > 0
            and (epoch - warmup_epochs) > 0
            and ((epoch - warmup_epochs) % refit_interval_epochs == 0)
        ):
            print(
                f"[HSF] refit_special_prototypes (batches={refit_batches}) ...",
                flush=True,
            )
            effective_hsf.refit_special_prototypes_from_loader(train_loader, num_batches=refit_batches)
        print(
            f"[Epoch {epoch+1}/{total_epochs}] "
            f"{'with HSF' if effective_hsf is not None else 'warmup (no HSF)'}",
            flush=True,
        )
        with EpochProfiler() as prof:
            train_metrics = train_one_epoch(
                model,
                train_loader,
                device,
                optimizer,
                hsf=effective_hsf,
                batch_transform=effective_batch_transform,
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
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "grad_norm_before": train_metrics.get("grad_norm_before"),
            "grad_norm_after": train_metrics.get("grad_norm_after"),
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],  # BTA
            "asr": asr_val,
            "epoch_time_sec": prof.wall_time,
            "max_gpu_mem_mb": (
                prof.max_mem_bytes / (1024.0 * 1024.0)
                if prof.max_mem_bytes is not None
                else None
            ),
            "seed": seed,
            "hsf_enforced": effective_hsf is not None,
        }
        for k, v in train_metrics.items():
            if k.startswith("hsf_"):
                metrics[k] = v
        print(metrics)
        logger.log(metrics)


if __name__ == "__main__":
    main()
