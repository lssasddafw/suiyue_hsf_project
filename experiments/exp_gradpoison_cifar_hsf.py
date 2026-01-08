# experiments/exp_gradpoison_cifar_hsf.py

import argparse
import os

import torch
import torch.nn.functional as F
import yaml

from hsf.attacks.grad_poison import build_grad_attack_from_config
from hsf.data.cifar import get_cifar_loaders
from hsf.defense.hsf_core import HSFDefense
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
        default="configs/gradpoison_cifar_resnet18_hsf.yaml",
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

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_cfg["name"])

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

    atk_cfg = cfg["attack"]
    grad_attack = build_grad_attack_from_config(atk_cfg)

    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"

    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]
    mode = def_cfg.get("mode", "full")
    inertia_cfg = def_cfg.get("inertia", {})
    random_boundary_seed = seed if mode == "random_boundary" else None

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

    # SSP 边界 + benign 拟合
    hsf.initialize_boundary(train_loader, num_batches=boundary_cfg["num_init_batches"])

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
    hsf.fit_benign_distributions(benign_grads)

    # 训练循环
    for epoch in range(total_epochs):
        print(f"[Epoch {epoch+1}/{total_epochs}] training with HSF + grad poison...", flush=True)
        with EpochProfiler() as prof:
            train_metrics = train_one_epoch(
                model,
                train_loader,
                device,
                optimizer,
                hsf=hsf,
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
