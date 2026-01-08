import torch


def assert_finite_tensor(x: torch.Tensor, name: str) -> None:
    if not torch.isfinite(x).all():
        bad = x[~torch.isfinite(x)]
        raise RuntimeError(
            f"[NaN/Inf] {name} has non-finite values. Example={bad[:5].detach().cpu()}"
        )


@torch.no_grad()
def assert_finite_model(model: torch.nn.Module) -> None:
    for n, p in model.named_parameters():
        if p is None:
            continue
        if not torch.isfinite(p).all():
            raise RuntimeError(f"[NaN/Inf] param {n} became non-finite")
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise RuntimeError(f"[NaN/Inf] grad {n} became non-finite")
