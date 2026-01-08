# experiments/exp_sensitivity_gmm_backdoor.py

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
        default="configs/sensitivity_gmm_backdoor_cifar_resnet18.yaml",
    )
    parser.add_argument(
        "--gmm_list",
        type=int,
        nargs="*",
        default=None,
        help="可选：覆盖 config.sensitivity.gmm_components_list",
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


def run_single_gmm(base_cfg: dict, gmm_components: int):
    """
    在给定 gmm_components 下跑完整的 BadNets + HSF 实验，
    返回 final (val_acc, asr)。
    """
    cfg = yaml.safe_load(yaml.dump(base_cfg))
    cfg["defense"]["energy"]["gmm_components"] = int(gmm_components)

    exp_cfg = cfg["experiment"]
    exp_name = f"{exp_cfg['name']}_gmm{gmm_components}"
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_name)

    print(f"[GMM-Sensitivity] gmm_components={gmm_components}")

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据 & 模型 & 优化器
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

    # 攻击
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

    # 防御：HSF
    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"
    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]

    mode = def_cfg.get("mode", "full")
    random_boundary_seed = cfg.get("seed", 42) if mode == "random_boundary" else None
    inertia_cfg = def_cfg.get("inertia", {})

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

    # SSP 边界 + 分层
    hsf.initialize_boundary(
        train_loader,
        num_batches=boundary_cfg["num_init_batches"],
    )

    # 收集 benign 梯度样本
    benign_grads = {layer: [] for layer in hsf.layer_param_names.keys()}
    model.train()
    train_iter = iter(train_loader)

    for _ in range(boundary_cfg["num_init_batches"]):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(device)
        y = y.to(device)

        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        for layer_name, g_vec in hsf.iter_layer_grads():
            benign_grads[layer_name].append(g_vec.copy())

    # 拟合 GMM 能量模型
    hsf.fit_benign_distributions(benign_grads)

    # 训练循环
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
            "gmm_components": gmm_components,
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
    cfg_path = args.config
    if not os.path.isfile(cfg_path):
        # 尝试已知的命名错误文件
        alt = cfg_path.replace("sensitivity_gmm_backdoor_cifar_resnet18", "sensitinity_lambda_backdoor_cifar_resnet18")
        if os.path.isfile(alt):
            print(f"[warn] Config not found at {cfg_path}, using {alt} instead")
            cfg_path = alt
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file {cfg_path} is empty or invalid YAML")

    if args.gmm_list is not None and len(args.gmm_list) > 0:
        gmm_list = args.gmm_list
    else:
        gmm_list = cfg.get("sensitivity", {}).get("gmm_components_list", [2])

    summary = []
    for m in gmm_list:
        acc, a = run_single_gmm(cfg, m)
        summary.append((m, acc, a))

    print("===== GMM Components Sensitivity Summary (M, val_acc, asr) =====")
    for m, acc, a in summary:
        print(f"M={m:2d}, val_acc={acc:.4f}, asr={a:.4f}")


if __name__ == "__main__":
    main()
