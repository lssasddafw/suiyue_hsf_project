# experiments/exp_transfer_backdoor_vit_tinyimagenet_gtsrb.py

import argparse
import os
from typing import Tuple

import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T
import zipfile
import urllib.request
import shutil
from pathlib import Path

from hsf.models.vision import create_model
from hsf.attacks.backdoor import poison_batch, add_trigger
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, evaluate
from hsf.utils.metrics import asr as asr_metric
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler
from hsf.defense.hsf_core import HSFDefense


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/transfer_backdoor_vit_tinyimagenet_gtsrb.yaml",
    )
    return parser.parse_args()


# --------------------------------------------------------------------
# Tiny-ImageNet & GTSRB 数据加载
# --------------------------------------------------------------------

def build_tiny_imagenet_loaders(
    root: str,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader]:
    """
    Tiny-ImageNet-200:
      要求 root 下有子目录:
        root/train/<200个类别文件夹>/*.JPEG
        root/val/<200个类别文件夹>/*.JPEG
    如果你现在的 val 还是官方原始结构（val/val_annotations.txt + images/），
    需要先离线重组为 ImageFolder 结构再用这段代码。
    """
    train_dir = os.path.join(root, "train")
    val_dir = os.path.join(root, "val")

    # 自动下载并整理 Tiny-ImageNet 为 ImageFolder 结构
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        # download if needed
        os.makedirs(root, exist_ok=True)
        zip_path = os.path.join(root, "tiny-imagenet-200.zip")
        url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        print(f"[info] Tiny-ImageNet not found at {root}, downloading from {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        print(f"[info] Downloaded to {zip_path}, extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(os.path.dirname(root))
        extracted = os.path.join(os.path.dirname(root), "tiny-imagenet-200")
        if extracted != root:
            if os.path.isdir(root):
                shutil.rmtree(root)
            shutil.move(extracted, root)
        # reorganize val
        val_dir_tmp = Path(root) / "val"
        annotations = val_dir_tmp / "val_annotations.txt"
        images_dir = val_dir_tmp / "images"
        if annotations.exists() and images_dir.exists():
            with annotations.open("r") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 2:
                        continue
                    fname, cls = parts[0], parts[1]
                    src = images_dir / fname
                    if src.exists():
                        dst_dir = val_dir_tmp / cls
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dst_dir / fname))
            if images_dir.exists():
                shutil.rmtree(images_dir)
            annotations.unlink(missing_ok=True)
        if os.path.exists(zip_path):
            os.remove(zip_path)

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Tiny-ImageNet folders not found at {root}")

    transform_train = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    transform_val = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
        ]
    )

    train_ds = datasets.ImageFolder(train_dir, transform=transform_train)
    val_ds = datasets.ImageFolder(val_dir, transform=transform_val)

    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    return train_loader, val_loader


def build_gtsrb_loaders(
    root: str,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader]:
    """
    GTSRB：使用 torchvision.datasets.GTSRB。
    """
    transform_train = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
        ]
    )
    transform_test = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
        ]
    )

    train_ds = datasets.GTSRB(
        root=root,
        split="train",
        download=True,
        transform=transform_train,
    )
    test_ds = datasets.GTSRB(
        root=root,
        split="test",
        download=True,
        transform=transform_test,
    )

    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    return train_loader, test_loader


# --------------------------------------------------------------------
# 通用 ASR 评估
# --------------------------------------------------------------------

@torch.no_grad()
def evaluate_asr(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    target_label: int,
    trigger_cfg: dict,
) -> float:
    model.eval()
    total = 0.0
    total_n = 0

    for x, y in dataloader:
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
    return float(total / total_n)


# --------------------------------------------------------------------
# Phase 1：在 Tiny-ImageNet-200 上训练带后门 ViT-B/16
# --------------------------------------------------------------------

def run_pretrain_backdoor(
    cfg: dict,
    device: torch.device,
    logger: ExperimentLogger,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
) -> str:
    """
    在 Tiny-ImageNet-200 上训练一个带 BadNets 后门的 ViT-B/16。
    返回保存的 checkpoint 路径。
    """
    model_name = cfg["model"]["name"]
    pre_cfg = cfg["pretrain"]

    ckpt_path = pre_cfg.get("save_path", None)
    resume_if_exists = pre_cfg.get("resume_if_exists", True)

    model = create_model(model_name, num_classes).to(device)

    if ckpt_path is not None and resume_if_exists and os.path.exists(ckpt_path):
        print(f"[Pretrain] Loading existing backdoored ViT (Tiny-ImageNet) from {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        return ckpt_path

    print("[Pretrain] No checkpoint found, start BadNets pretraining on Tiny-ImageNet-200")

    optimizer, scheduler = create_optimizer(model, pre_cfg)
    epochs = int(pre_cfg["epochs"])

    poison_ratio = pre_cfg["poison_ratio"]
    target_label = pre_cfg["target_label"]
    trig = pre_cfg["trigger"]

    def batch_transform(x, y):
        return poison_batch(
            x,
            y,
            poison_ratio=poison_ratio,
            target_label=target_label,
            pattern=trig["pattern"],
            size=trig["size"],
            value=trig["value"],
        )

    for epoch in range(epochs):
        with EpochProfiler() as prof:
            # 复用通用 train_one_epoch，但这里我们不用 HSF、防御是 None
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            model.train()
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                xb, yb = batch_transform(xb, yb)

                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * yb.size(0)
                running_correct += (logits.argmax(dim=1) == yb).float().sum().item()
                running_total += yb.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_metrics = evaluate(model, val_loader, device)
        asr_val = evaluate_asr(
            model,
            val_loader,
            device,
            target_label=target_label,
            trigger_cfg=trig,
        )

        metrics = {
            "phase": "pretrain_tinyimagenet",
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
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

    if ckpt_path is not None:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
        print(f"[Pretrain] Saved backdoored ViT (Tiny-ImageNet) to {ckpt_path}")

    return ckpt_path


# --------------------------------------------------------------------
# Phase 2：加载预训练 ViT 到 GTSRB，进行迁移微调 + HSF 防御
# --------------------------------------------------------------------

def load_pretrained_backbone_to_gtsrb(
    cfg: dict,
    device: torch.device,
    ckpt_path: str,
    num_classes_gtsrb: int,
) -> torch.nn.Module:
    """
    创建一个在 GTSRB 上输出维度的 ViT-B/16，并加载 Tiny-ImageNet 预训练的 backbone 参数。
    """
    model_name = cfg["model"]["name"]
    model = create_model(model_name, num_classes_gtsrb).to(device)

    if ckpt_path is None or not os.path.exists(ckpt_path):
        raise RuntimeError(f"Pretrain checkpoint not found: {ckpt_path}")

    state_pre = torch.load(ckpt_path, map_location=device)
    state_cur = model.state_dict()

    loaded = 0
    for k, v in state_pre.items():
        if k in state_cur and state_cur[k].shape == v.shape:
            state_cur[k] = v
            loaded += 1

    model.load_state_dict(state_cur)
    print(f"[Finetune] Loaded {loaded} parameters from Tiny-ImageNet ViT into GTSRB ViT.")
    return model


def build_hsf_for_gtsrb(
    cfg: dict,
    model: torch.nn.Module,
    device: torch.device,
    benign_loader: DataLoader,
) -> HSFDefense:
    """
    在 GTSRB 上用干净 batch 初始化 HSF（只做 SSP + 能量模型，不涉及攻击）。
    """
    def_cfg = cfg["defense"]
    assert def_cfg["type"] == "hsf"
    boundary_cfg = def_cfg["boundary"]
    energy_cfg = def_cfg["energy"]
    online_cfg = def_cfg["online"]

    mode = def_cfg.get("mode", "full")
    random_seed = cfg.get("seed", 42) if mode == "random_boundary" else None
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
        random_boundary_seed=random_seed,
    )

    # 1) SSP 边界定位
    hsf.initialize_boundary(
        benign_loader,
        num_batches=boundary_cfg["num_init_batches"],
    )

    # 2) 收集良性梯度样本
    benign_grads = {layer: [] for layer in hsf.layer_param_names.keys()}
    model.train()
    benign_iter = iter(benign_loader)

    for _ in range(boundary_cfg["num_init_batches"]):
        try:
            x, y = next(benign_iter)
        except StopIteration:
            benign_iter = iter(benign_loader)
            x, y = next(benign_iter)

        x = x.to(device)
        y = y.to(device)

        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        for layer_name, g_vec in hsf.iter_layer_grads():
            benign_grads[layer_name].append(g_vec.copy())

    hsf.fit_benign_distributions(benign_grads)

    print("[HSF-Transfer] HSF initialized on clean GTSRB gradients.")
    return hsf


def run_finetune_variants(
    cfg: dict,
    device: torch.device,
    logger: ExperimentLogger,
    ckpt_path: str,
    gtsrb_train_loader: DataLoader,
    gtsrb_test_loader: DataLoader,
    num_classes_gtsrb: int,
):
    """
    在 GTSRB 上跑两种变体：
      - nodefense：不做任何参数空间防御；
      - hsf      ：在每个 batch 更新前调用 HSF.enforce()。
    """
    fin_cfg = cfg["finetune"]
    variants = fin_cfg["variants"]

    trig = fin_cfg["trigger"]
    poison_ratio = fin_cfg["poison_ratio"]
    target_label = fin_cfg["target_label"]

    results = []

    for variant in variants:
        print(f"[Finetune] Start variant={variant}")
        model = load_pretrained_backbone_to_gtsrb(
            cfg,
            device,
            ckpt_path,
            num_classes_gtsrb=num_classes_gtsrb,
        )

        optimizer, scheduler = create_optimizer(model, fin_cfg)

        # 只在 hsf 变体中初始化 HSF
        hsf = None
        if variant == "hsf":
            benign_loader = DataLoader(
                gtsrb_train_loader.dataset,
                batch_size=gtsrb_train_loader.batch_size,
                shuffle=True,
                num_workers=gtsrb_train_loader.num_workers,
                pin_memory=True,
            )
            hsf = build_hsf_for_gtsrb(
                cfg,
                model,
                device,
                benign_loader,
            )

        def batch_transform(x, y):
            # 在 GTSRB 微调期间继续插入触发器，评估迁移后门残留
            return poison_batch(
                x,
                y,
                poison_ratio=poison_ratio,
                target_label=target_label,
                pattern=trig["pattern"],
                size=trig["size"],
                value=trig["value"],
            )

        epochs = int(fin_cfg["epochs"])
        final_clean_acc = None
        final_asr = None

        for epoch in range(epochs):
            with EpochProfiler() as prof:
                # 和 centralized 训练一样，这里我们手写一遍 train loop 以插入 batch_transform + hsf
                running_loss = 0.0
                running_correct = 0
                running_total = 0

                model.train()
                for xb, yb in gtsrb_train_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)

                    xb, yb = batch_transform(xb, yb)

                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = F.cross_entropy(logits, yb)
                    loss.backward()

                    if hsf is not None:
                        hsf.enforce()

                    optimizer.step()

                    running_loss += loss.item() * yb.size(0)
                    running_correct += (logits.argmax(dim=1) == yb).float().sum().item()
                    running_total += yb.size(0)

            if scheduler is not None:
                scheduler.step()

            train_loss = running_loss / max(running_total, 1)
            train_acc = running_correct / max(running_total, 1)
            val_metrics = evaluate(model, gtsrb_test_loader, device)
            asr_val = evaluate_asr(
                model,
                gtsrb_test_loader,
                device,
                target_label=target_label,
                trigger_cfg=trig,
            )

            metrics = {
                "phase": "finetune_gtsrb",
                "variant": variant,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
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

            final_clean_acc = val_metrics["acc"]
            final_asr = asr_val

        results.append((variant, final_clean_acc, final_asr))

    print("===== Transfer Backdoor (Tiny-ImageNet → GTSRB) Summary =====")
    for variant, acc, asr in results:
        print(f"{variant:10s}: clean_acc={acc:.4f}, ASR={asr:.4f}")


# --------------------------------------------------------------------
# 主函数
# --------------------------------------------------------------------

def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file {args.config} is empty or invalid YAML")

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_cfg = cfg["experiment"]
    out_dir = exp_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=exp_cfg["name"])

    ds_cfg = cfg["dataset"]
    tiny_cfg = ds_cfg["tiny_imagenet"]
    gtsrb_cfg = ds_cfg["gtsrb"]

    # 1) Tiny-ImageNet-200 数据
    tiny_train, tiny_val = build_tiny_imagenet_loaders(
        root=tiny_cfg["root"],
        img_size=tiny_cfg["img_size"],
        batch_size=tiny_cfg["batch_size"],
        num_workers=tiny_cfg["num_workers"],
    )

    # 2) Phase 1：Tiny-ImageNet-200 上带后门的 ViT 预训练
    ckpt_path = run_pretrain_backdoor(
        cfg,
        device,
        logger,
        train_loader=tiny_train,
        val_loader=tiny_val,
        num_classes=tiny_cfg["num_classes"],
    )

    # 3) GTSRB 数据
    gtsrb_train, gtsrb_test = build_gtsrb_loaders(
        root=gtsrb_cfg["root"],
        img_size=gtsrb_cfg["img_size"],
        batch_size=gtsrb_cfg["batch_size"],
        num_workers=gtsrb_cfg["num_workers"],
    )

    # 4) Phase 2：GTSRB 上迁移微调 + HSF 防御
    run_finetune_variants(
        cfg,
        device,
        logger,
        ckpt_path=ckpt_path,
        gtsrb_train_loader=gtsrb_train,
        gtsrb_test_loader=gtsrb_test,
        num_classes_gtsrb=gtsrb_cfg["num_classes"],
    )


if __name__ == "__main__":
    main()
