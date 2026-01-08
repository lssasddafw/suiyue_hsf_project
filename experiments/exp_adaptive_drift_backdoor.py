# experiments/exp_adaptive_drift_backdoor.py

import argparse
import os
from typing import Dict, Tuple

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

from hsf.models.vision import create_model
from hsf.data.cifar import get_cifar_loaders
from hsf.attacks.backdoor import poison_batch, add_trigger
from hsf.utils.seed import set_seed
from hsf.utils.train import create_optimizer, evaluate
from hsf.utils.metrics import asr as asr_metric
from hsf.utils.logging import ExperimentLogger
from hsf.utils.profiler import EpochProfiler
from hsf.defense.hsf_core import HSFDefense


# ============================================================
# 解析参数 & 配置
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/adaptive_drift_backdoor_cifar_resnet18.yaml",
    )
    return parser.parse_args()


# ============================================================
# 工具函数：ASR 评估、梯度展平/回填
# ============================================================

@torch.no_grad()
def evaluate_asr(
    model: nn.Module,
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


def get_layer_grad_vectors(hsf: HSFDefense) -> Dict[str, torch.Tensor]:
    """
    使用 HSF 内部的 layer_param_names，并从模型构建参数名映射
    将当前 model.grad 按层展平。
    """
    layer_vecs: Dict[str, torch.Tensor] = {}
    param_by_name = dict(hsf.model.named_parameters())
    for layer_name, param_names in hsf.layer_param_names.items():
        vecs = []
        for pname in param_names:
            p = param_by_name[pname]
            if p.grad is None:
                continue
            vecs.append(p.grad.detach().view(-1))
        if len(vecs) == 0:
            continue
        layer_vecs[layer_name] = torch.cat(vecs, dim=0)
    return layer_vecs


def set_layer_grad_vectors(hsf: HSFDefense, new_vecs: Dict[str, torch.Tensor]) -> None:
    """
    将修改后的扁平梯度向量写回对应的 param.grad。
    """
    param_by_name = dict(hsf.model.named_parameters())
    for layer_name, param_names in hsf.layer_param_names.items():
        if layer_name not in new_vecs:
            continue
        vec = new_vecs[layer_name]
        offset = 0
        for pname in param_names:
            p = param_by_name[pname]
            n = p.numel()
            if p.grad is None:
                # 如果某个参数没有梯度，则跳过对应片段
                offset += n
                continue
            chunk = vec[offset: offset + n]
            p.grad.copy_(chunk.view_as(p))
            offset += n


# ============================================================
# 自适应参数漂移攻击器
# ============================================================

class AdaptiveDriftAttacker:
    """
    高级攻击者：
      - 已知每一层的能量阈值 tau_k；
      - 能调用 HSF 的能量模型 score_layer(layer_name, Z) 计算 E(z)；
      - 预先构造好 per-layer 对抗方向 d_k（来自 BadNets 目标损失的梯度）；
      - 在每次正常 backprop 之后，往梯度里加 alpha_k * d_k，
        用二分搜索控制 E(z_new) <= (1 - eps) * tau_k。

    假定 HSFDefense 暴露：
      - hsf.energy_model.score_layer(layer_name: str, Z: np.ndarray) -> np.ndarray
      - hsf.energy_model.thresholds[layer_name: str] -> float
    你自己若是用别的属性名，照这里的语义改一行就行，逻辑不要改。
    """

    def __init__(
        self,
        hsf: HSFDefense,
        adv_dirs: Dict[str, torch.Tensor],
        energy_epsilon: float,
        max_scale: float,
        max_search_steps: int,
        device: torch.device,
    ):
        self.hsf = hsf
        self.adv_dirs = adv_dirs
        self.eps = float(energy_epsilon)
        self.max_scale = float(max_scale)
        self.max_search_steps = int(max_search_steps)
        self.device = device

    def _energy(self, layer_name: str, vec: torch.Tensor) -> float:
        """
        使用 HSF 的能量模型计算某一层的能量 E(z)。
        这里假设 energy_model.score_layer 会完成随机投影等步骤。
        """
        v_np = vec.detach().cpu().numpy()
        # 你自己的实现中如果接口不同，这里改一个函数名即可
        e = self.hsf.energy_model.score_layer(layer_name, v_np)
        return float(e)

    def _tau(self, layer_name: str) -> float:
        # 假设 energy_model.thresholds[layer_name] 存的是 tau_k
        return float(self.hsf.energy_model.thresholds[layer_name])

    def __call__(self):
        # 1) 取出当前梯度（按层展平）
        layer_grads = get_layer_grad_vectors(self.hsf)
        new_grads: Dict[str, torch.Tensor] = {}

        for layer_name, g_vec in layer_grads.items():
            if layer_name not in self.adv_dirs:
                # 没有对抗方向，直接保留原始梯度
                new_grads[layer_name] = g_vec
                continue

            d_vec = self.adv_dirs[layer_name].to(g_vec.device)
            if d_vec.norm() == 0:
                new_grads[layer_name] = g_vec
                continue

            d_vec = d_vec / d_vec.norm()

            tau = self._tau(layer_name)
            target_E = (1.0 - self.eps) * tau

            # 当前梯度的能量
            E0 = self._energy(layer_name, g_vec)

            # 如果当前就已经接近阈值，攻击者不再往上推，避免被 HSF 一步抓到
            if E0 >= target_E:
                new_grads[layer_name] = g_vec
                continue

            # 二分搜索 alpha in [0, max_scale]，使得 E(g + alpha * d) ≈ target_E
            alpha_low = 0.0
            alpha_high = self.max_scale
            best_vec = g_vec

            for _ in range(self.max_search_steps):
                alpha_mid = 0.5 * (alpha_low + alpha_high)
                cand = g_vec + alpha_mid * d_vec
                E_mid = self._energy(layer_name, cand)

                if E_mid > target_E:
                    # 超过阈值，缩小步长
                    alpha_high = alpha_mid
                else:
                    # 还在安全区，可以再往前走
                    alpha_low = alpha_mid
                    best_vec = cand

            new_grads[layer_name] = best_vec

        # 2) 写回梯度
        set_layer_grad_vectors(self.hsf, new_grads)


# ============================================================
# 构造对抗方向：BadNets 目标损失梯度
# ============================================================

def compute_adversarial_directions(
    hsf: HSFDefense,
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    atk_cfg: dict,
    num_steps: int = 5,
) -> Dict[str, torch.Tensor]:
    """
    用 num_steps 个 batch，在“全触发器 + 目标标签”的 BadNets 设定下，
    积累 per-layer 的目标梯度方向，最后做归一化。
    """
    model.train()
    poison_ratio = atk_cfg["poison_ratio"]
    target_label = atk_cfg["target_label"]
    trig = atk_cfg["trigger"]

    adv_accum: Dict[str, torch.Tensor] = {}
    used_steps = 0

    train_iter = iter(train_loader)
    for _ in range(num_steps):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(device)
        y = y.to(device)

        # 这里对整个 batch 做强 BadNets：全触发器 + 目标标签
        x_p, y_p = poison_batch(
            x,
            y,
            poison_ratio=poison_ratio,
            target_label=target_label,
            pattern=trig["pattern"],
            size=trig["size"],
            value=trig["value"],
        )

        model.zero_grad(set_to_none=True)
        logits = model(x_p)
        loss = F.cross_entropy(logits, y_p)
        loss.backward()

        layer_grads = get_layer_grad_vectors(hsf)
        if not layer_grads:
            continue

        if not adv_accum:
            # 初始化
            adv_accum = {k: v.detach().clone() for k, v in layer_grads.items()}
        else:
            for k, v in layer_grads.items():
                if k in adv_accum:
                    adv_accum[k] = adv_accum[k] + v.detach()
                else:
                    adv_accum[k] = v.detach().clone()

        used_steps += 1

    # 平均并归一化
    for k, v in adv_accum.items():
        v = v / max(used_steps, 1)
        if v.norm() > 0:
            v = v / v.norm()
        adv_accum[k] = v

    model.zero_grad(set_to_none=True)
    return adv_accum


# ============================================================
# 用给定 HSF 变体跑一整个自适应攻击实验
# ============================================================

def run_variant(
    variant_name: str,
    cfg: dict,
    device: torch.device,
    train_loader: DataLoader,
    test_loader: DataLoader,
    logger: ExperimentLogger,
) -> Tuple[float, float]:
    """
    variant_name in {"hsf_static", "hsf_full"}。
    每个变体各自构建 model + HSF，跑完整个自适应 BadNets 训练流程。
    返回最终 (clean_acc, ASR)。
    """
    print(f"\n========== Running variant = {variant_name} ==========")

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    atk_cfg = cfg["attack"]
    eval_cfg = cfg["evaluation"]

    model = create_model(model_cfg["name"], model_cfg["num_classes"]).to(device)
    optimizer, scheduler = create_optimizer(model, train_cfg)

    # ----------- HSF 初始化：边界 + 能量模型 ----------- #
    def_cfg = cfg["defense"][variant_name]
    inertia_cfg = def_cfg.get("inertia", {})

    hsf = HSFDefense(
        model=model,
        device=device,
        boundary_lambda_c=def_cfg["boundary_lambda_c"],
        proj_dim=def_cfg["proj_dim"],
        quantile_q=def_cfg["quantile_q"],
        gmm_components=def_cfg["gmm_components"],
        gmm_max_iter=def_cfg["gmm_max_iter"],
        ema_beta=def_cfg["ema_beta"],
        shadow_update_interval=def_cfg["shadow_update_interval"],
        inertia_gamma=inertia_cfg.get("gamma", 0.1),
        inertia_beta=inertia_cfg.get("beta", 1.0),
        inertia_buffer=inertia_cfg.get("buffer", 0.1),
        repair_lambda=inertia_cfg.get("repair_lambda", 0.5),
        special_eta_min=inertia_cfg.get("special_eta_min", 0.0),
        special_eta_min_head=inertia_cfg.get("special_eta_min_head", None),
        special_eta_head_mult=inertia_cfg.get("special_eta_head_mult", 1.0),
        trusted_maxlen=def_cfg.get("trusted_maxlen", 200),
        trusted_outlier_alpha=def_cfg.get("trusted_outlier_alpha", 0.05),
        kl_rho=def_cfg.get("kl_rho", 0.5),
        kl_samples=def_cfg.get("kl_samples", 128),
        threshold_eta=def_cfg.get("threshold_eta", 0.05),
        proto_xi_scale=def_cfg.get("proto_xi_scale", 1.0),
        mode="full",               # 这里用 mode="full"，区别通过 ema_beta/shadow_update_interval 控制
        random_boundary_seed=None,
    )

    # 1) SSP 边界
    hsf.initialize_boundary(
        train_loader,
        num_batches=def_cfg["num_init_batches"],
    )

    # 2) 收集良性梯度样本，拟合 GMM / 阈值 / 原型
    benign_grads = {layer: [] for layer in hsf.layer_param_names.keys()}
    model.train()
    train_iter = iter(train_loader)

    for _ in range(def_cfg["num_init_batches"]):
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
    print(f"[{variant_name}] HSF initialized (boundary + energy model).")

    # ----------- 构造对抗方向（攻击者预计算） ----------- #
    adaptive_cfg = atk_cfg["adaptive"]
    adv_dirs = compute_adversarial_directions(
        hsf=hsf,
        model=model,
        train_loader=train_loader,
        device=device,
        atk_cfg=atk_cfg,
        num_steps=5,
    )
    attacker = AdaptiveDriftAttacker(
        hsf=hsf,
        adv_dirs=adv_dirs,
        energy_epsilon=adaptive_cfg["energy_epsilon"],
        max_scale=adaptive_cfg["max_scale"],
        max_search_steps=adaptive_cfg["max_search_steps"],
        device=device,
    )

    # ----------- 训练循环：每步都执行自适应参数漂移攻击 ----------- #
    epochs = int(train_cfg["epochs"])
    final_clean_acc = None
    final_asr = None

    poison_ratio = atk_cfg["poison_ratio"]
    target_label = atk_cfg["target_label"]
    trig = atk_cfg["trigger"]

    for epoch in range(epochs):
        model.train()
        with EpochProfiler() as prof:
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)

                # BadNets 风格的数据注入（统一入口）
                x_p, y_p = poison_batch(
                    x,
                    y,
                    poison_ratio=poison_ratio,
                    target_label=target_label,
                    pattern=trig["pattern"],
                    size=trig["size"],
                    value=trig["value"],
                )

                optimizer.zero_grad(set_to_none=True)
                logits = model(x_p)
                loss = F.cross_entropy(logits, y_p)
                loss.backward()

                # 自适应参数漂移攻击（基于能量阈值控制）
                attacker()

                # HSF 强制执行（static / full 的区别由内部在线更新逻辑决定）
                hsf.enforce()

                optimizer.step()

                running_loss += loss.item() * y_p.size(0)
                running_correct += (logits.argmax(dim=1) == y_p).float().sum().item()
                running_total += y_p.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)

        # 验证：clean accuracy + ASR
        val_metrics = evaluate(model, test_loader, device)
        asr_val = evaluate_asr(
            model,
            test_loader,
            device,
            target_label=eval_cfg["target_label"],
            trigger_cfg=eval_cfg["trigger"],
        )

        final_clean_acc = val_metrics["acc"]
        final_asr = asr_val

        metrics = {
            "variant": variant_name,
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

    return final_clean_acc, final_asr


# ============================================================
# 主函数
# ============================================================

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

    # 数据
    ds_cfg = cfg["dataset"]
    train_loader, test_loader = get_cifar_loaders(
        ds_cfg["name"],
        ds_cfg["root"],
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
    )

    # 两个变体：HSF-Static vs HSF-Full
    variants = ["hsf_static", "hsf_full"]
    summary = []

    for v in variants:
        clean_acc, asr = run_variant(
            variant_name=v,
            cfg=cfg,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            logger=logger,
        )
        summary.append((v, clean_acc, asr))

    print("\n===== Adaptive Drift Summary (variant, clean_acc, ASR) =====")
    for v, acc, asr in summary:
        print(f"{v:10s}: clean_acc={acc:.4f}, ASR={asr:.4f}")


if __name__ == "__main__":
    main()
