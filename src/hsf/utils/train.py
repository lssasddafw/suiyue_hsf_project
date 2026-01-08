from typing import Optional, Callable, Dict, Any
import math
import os
import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

from .metrics import accuracy
from .debug import assert_finite_tensor, assert_finite_model


def _get_float(cfg: Dict[str, Any], key: str, default: float) -> float:
    """YAML config sometimes loads numbers as strings; force conversion."""
    value = cfg.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"training.{key} must be numeric (got {value!r})") from exc


def create_optimizer(model: torch.nn.Module, train_cfg: Dict[str, Any]):
    opt = SGD(
        model.parameters(),
        lr=_get_float(train_cfg, "lr", 0.1),
        momentum=_get_float(train_cfg, "momentum", 0.9),
        weight_decay=_get_float(train_cfg, "weight_decay", 5e-4),
    )
    sched = None
    if train_cfg.get("scheduler", "cosine") == "cosine":
        sched = CosineAnnealingLR(opt, T_max=train_cfg.get("epochs", 30))
    return opt, sched


def train_one_epoch(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    optimizer,
    hsf: Optional[object] = None,
    batch_transform: Optional[Callable] = None,
    grad_attack: Optional[Callable[[torch.nn.Module], None]] = None,
):
    def grad_global_norm(m: torch.nn.Module) -> float:
        s = 0.0
        for p in m.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            s += float(torch.sum(g * g))
        return math.sqrt(s)

    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_samples = 0
    gn_before_sum = 0.0
    gn_after_sum = 0.0
    gn_steps = 0

    finite_check_interval = int(os.environ.get("HSF_FINITE_CHECK_INTERVAL", "0") or 0)
    grad_norm_interval = int(os.environ.get("HSF_GRAD_NORM_INTERVAL", "10") or 10)
    grad_clip = float(os.environ.get("HSF_GRAD_CLIP", "5.0") or 5.0)
    step = 0

    for x, y in dataloader:
        step += 1
        if batch_transform is not None:
            x, y = batch_transform(x, y)
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        # Guard: 如果出现 NaN/Inf 的 loss，跳过该 batch，避免训练崩溃
        if not torch.isfinite(loss):
            print(f"[train_one_epoch] non-finite loss at step={step}, skip batch.", flush=True)
            continue
        assert_finite_tensor(loss.detach(), "loss")
        loss.backward()

        # 梯度攻击后检查梯度是否有限，避免将 NaN/Inf 传入优化器
        non_finite_grad = False
        if grad_attack is not None:
            grad_attack(model)
            for p in model.parameters():
                if p.grad is None:
                    continue
                if not torch.isfinite(p.grad).all():
                    non_finite_grad = True
                    break
            if non_finite_grad:
                print(f"[train_one_epoch] non-finite grad after attack at step={step}, skip batch.", flush=True)
                continue
            if finite_check_interval > 0 and (step % finite_check_interval == 0):
                assert_finite_model(model)

        if hsf is not None:
            if grad_norm_interval > 0 and (step % grad_norm_interval == 0):
                gn_before = grad_global_norm(model)
            # Allow HSF to optionally synchronize optimizer state (e.g., momentum buffers)
            # with its gradient edits.
            hsf.enforce(optimizer=optimizer)
            if grad_norm_interval > 0 and (step % grad_norm_interval == 0):
                gn_after = grad_global_norm(model)
                gn_before_sum += gn_before
                gn_after_sum += gn_after
                gn_steps += 1
            if finite_check_interval > 0 and (step % finite_check_interval == 0):
                assert_finite_model(model)
        else:
            if finite_check_interval > 0 and (step % finite_check_interval == 0):
                assert_finite_model(model)

        # Gradient clipping to contain explosion
        clip_val = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        # clip_val 可能是 float 或 tensor，统一用 math.isfinite 判断避免构造 tensor 的警告
        import math
        cv = float(clip_val) if not isinstance(clip_val, float) else clip_val
        if not math.isfinite(cv):
            print(f"[train_one_epoch] non-finite grad norm after clip at step={step}, skip batch.", flush=True)
            continue

        optimizer.step()
        if finite_check_interval > 0 and (step % finite_check_interval == 0):
            assert_finite_model(model)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits, y) * bs
        n_samples += bs

    metrics = {
        "loss": total_loss / max(n_samples, 1),
        "acc": total_acc / max(n_samples, 1),
    }
    if gn_steps > 0:
        metrics["grad_norm_before"] = gn_before_sum / gn_steps
        metrics["grad_norm_after"] = gn_after_sum / gn_steps

    if hsf is not None and hasattr(hsf, "consume_audit"):
        audit = hsf.consume_audit()
        if isinstance(audit, dict):
            for k, v in audit.items():
                metrics[f"hsf_{k}"] = v
    return metrics


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataloader, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_samples = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits, y) * bs
        n_samples += bs

    return {
        "loss": total_loss / max(n_samples, 1),
        "acc": total_acc / max(n_samples, 1),
    }
