# experiments/exp_train_bert_sst2.py


import argparse
import os
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from hsf.data.sst2 import get_sst2_loaders
from hsf.models.text import create_text_model
from hsf.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=str, default="./data/sst2_cache", help="HF 数据缓存目录")
    p.add_argument("--output", type=str, default="outputs/bert_sst2_clean.pth", help="保存权重路径")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-seq-length", type=int, default=128)
    p.add_argument("--val-interval", type=int, default=1)
    p.add_argument("--max-train-steps", type=int, default=None, help="每个 epoch 最多训练步数，None 表示全量")
    p.add_argument("--max-val-steps", type=int, default=None, help="验证最多步数，None 表示全量")
    p.add_argument("--device", type=str, default=None, help="可指定 cuda / cpu")
    return p.parse_args()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, max_steps: int = None) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for step, batch in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            labels = batch["labels"].to(device)
            logits = model(**inputs)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_steps: int = None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(**inputs)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    avg_acc = total_correct / max(total, 1)
    return avg_loss, avg_acc


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_loader, val_loader, _ = get_sst2_loaders(
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        num_workers=args.num_workers,
    )

    model = create_text_model("bert_base_uncased", num_classes=2).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_acc = 0.0
    Path(os.path.dirname(args.output) or ".").mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, max_steps=args.max_train_steps
        )
        val_acc = evaluate(model, val_loader, device, max_steps=args.max_val_steps) if (epoch + 1) % args.val_interval == 0 else float("nan")

        print(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
            }
        )

        if not torch.isnan(torch.tensor(val_acc)) and val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "val_acc": val_acc}, args.output)
            print(f"[Checkpoint] Saved best to {args.output} (val_acc={val_acc:.4f})")

    if not os.path.isfile(args.output):
        torch.save({"model_state": model.state_dict(), "val_acc": best_acc}, args.output)
        print(f"[Checkpoint] Saved final to {args.output}")


if __name__ == "__main__":
    main()
