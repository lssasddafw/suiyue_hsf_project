# experiments/exp_ssp_boundary_sst2_bert.py
#
# SSP boundary on SST-2 with BERT-base, aligned with CIFAR/VIT pipeline:
# - ckpt_seed: log naming
# - ssp_seed: sampling subset (indices printed)
# - layer scores via gradient variance + maxabs (compute_layer_scores_text)

import argparse
import os
import re
from collections import OrderedDict
from typing import Dict, List, Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from hsf.data.sst2 import get_sst2_loaders
from hsf.models.text import create_text_model
from hsf.utils.logging import ExperimentLogger
from hsf.utils.plotting import plot_layer_scores
from hsf.utils.seed import set_seed
from hsf.utils.data_sampling import build_ssp_loader
from transformers import DataCollatorWithPadding


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SSP boundary on SST-2 with BERT-base")
    p.add_argument("--config", type=str, default="configs/ssp_sst2_bert_base.yaml")
    p.add_argument("--ckpt_seed", type=int, default=1, help="Seed for ckpt/log naming")
    p.add_argument("--ssp_seed", type=int, default=1, help="Seed for SSP sampling subset")
    p.add_argument("--train-if-missing", action="store_true", help="若 checkpoint 缺失，先快速微调后再 SSP")
    p.add_argument("--train-epochs", type=int, default=1, help="快速微调轮数")
    p.add_argument("--train-max-steps", type=int, default=200, help="每轮最多训练步数，None 表示全量")
    p.add_argument("--train-lr", type=float, default=2e-5, help="微调学习率")
    p.add_argument("--train-weight-decay", type=float, default=0.0, help="微调 weight decay")
    return p.parse_args()


def map_layer_to_block(layer_name: str) -> str:
    if layer_name.startswith("bert.embeddings"):
        return "embeddings"
    if "encoder.layer" in layer_name:
        parts = layer_name.split(".")
        try:
            idx = parts.index("layer")
            layer_id = parts[idx + 1]
            return f"encoder_layer_{layer_id}"
        except (ValueError, IndexError):
            return "encoder"
    if layer_name.startswith("bert.pooler") or layer_name.startswith("classifier"):
        return "head"
    return "other"


def build_layer_param_mapping(model: torch.nn.Module) -> "OrderedDict[str, List[str]]":
    temp: Dict[str, List[str]] = {}
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        block = map_layer_to_block(pname)
        temp.setdefault(block, []).append(pname)

    ordered_keys = ["embeddings"] + [f"encoder_layer_{i}" for i in range(12)] + ["head", "other"]
    mapping: "OrderedDict[str, List[str]]" = OrderedDict()
    for k in ordered_keys:
        if k in temp:
            mapping[k] = temp[k]
    for k, v in temp.items():
        if k not in mapping:
            mapping[k] = v
    return mapping


def compute_layer_scores_text(
    model: torch.nn.Module,
    layer_param_names: Dict[str, List[str]],
    dataloader,
    device: torch.device,
    lambda_c: float = 1.0,
    max_batches: int = 8,
) -> "OrderedDict[str, float]":
    model.eval()
    energy_traces: "OrderedDict[str, List[float]]" = OrderedDict((lname, []) for lname in layer_param_names.keys())
    maxabs_traces: "OrderedDict[str, List[float]]" = OrderedDict((lname, []) for lname in layer_param_names.keys())

    for b_idx, batch in enumerate(dataloader):
        if b_idx >= max_batches:
            break
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        labels = batch["labels"].to(device)

        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(**inputs)
            loss = F.cross_entropy(logits, labels)
        loss.backward()

        for lname, param_names in layer_param_names.items():
            layer_energy = 0.0
            layer_count = 0
            layer_maxabs = 0.0
            for pname in param_names:
                param = model.get_parameter(pname)
                if param.grad is None:
                    continue
                g_flat = param.grad.detach().view(-1)
                if g_flat.numel() == 0:
                    continue
                layer_energy += float((g_flat * g_flat).sum().item())
                layer_count += g_flat.numel()
                layer_maxabs = max(layer_maxabs, float(g_flat.abs().max().item()))
            if layer_count > 0:
                layer_energy /= layer_count
            energy_traces[lname].append(layer_energy)
            maxabs_traces[lname].append(layer_maxabs)

    scores: "OrderedDict[str, float]" = OrderedDict()
    for lname in layer_param_names.keys():
        e = np.asarray(energy_traces[lname], dtype=np.float64)
        m = np.asarray(maxabs_traces[lname], dtype=np.float64)
        var_e = float(np.var(e)) if e.size > 0 else 0.0
        var_m = float(np.var(m)) if m.size > 0 else 0.0
        scores[lname] = var_e + float(lambda_c) * var_m
    return scores


def train_quick_sst2(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    max_steps: int,
    lr: float,
    weight_decay: float,
) -> None:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    step = 0
    for epoch in range(epochs):
        for batch in train_loader:
            if max_steps is not None and step >= max_steps:
                break
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            step += 1
        if max_steps is not None and step >= max_steps:
            break

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            labels = batch["labels"].to(device)
            logits = model(**inputs)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    val_acc = correct / max(total, 1)
    print(f"[SSP][BERT] quick fine-tune done. val_acc={val_acc:.4f}")


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    ssp_cfg = cfg["ssp"]

    # allow ckpt_seed override from config / filename / checkpoint path
    ckpt_seed_cfg = model_cfg.get("ckpt_seed", None)
    if ckpt_seed_cfg is not None:
        args.ckpt_seed = int(ckpt_seed_cfg)
    else:
        m = re.search(r"_s(\d+)\.ya?ml$", os.path.basename(args.config))
        if m:
            args.ckpt_seed = int(m.group(1))
        else:
            ckpt_path_tmp = model_cfg.get("checkpoint", "")
            m2 = re.search(r"seed(\d+)", ckpt_path_tmp)
            if m2:
                args.ckpt_seed = int(m2.group(1))

    set_seed(args.ckpt_seed)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    boundary_alpha = float(ssp_cfg.get("boundary_alpha", 1.0))
    boundary_candidate_range = ssp_cfg.get("boundary_candidate_range", [1, 10])
    if isinstance(boundary_candidate_range, (list, tuple)) and len(boundary_candidate_range) == 2:
        c_min, c_max = int(boundary_candidate_range[0]), int(boundary_candidate_range[1])
        if c_min > c_max:
            c_min, c_max = c_max, c_min
    else:
        c_min, c_max = 1, 10
    num_repeats = max(1, int(ssp_cfg.get("num_repeats", 1)))

    out_dir = os.path.join(exp_cfg["output_dir"], f"ckpt{args.ckpt_seed}_ssp{args.ssp_seed}")
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"{exp_cfg['name']}_ckpt{args.ckpt_seed}_ssp{args.ssp_seed}")

    batch_size = ds_cfg.get("batch_size", 32)
    train_loader, val_loader, tokenizer = get_sst2_loaders(
        cache_dir=ds_cfg["cache_dir"],
        batch_size=batch_size,
        max_seq_length=ds_cfg.get("max_seq_length", 128),
        num_workers=ds_cfg.get("num_workers", 4),
        seed=args.ckpt_seed,
    )
    base_loader = train_loader if ds_cfg.get("split", "train") == "train" else val_loader
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    ssp_loader, ssp_indices = build_ssp_loader(
        dataset=base_loader.dataset,
        batch_size=batch_size,
        num_batches=ssp_cfg.get("num_batches", 8),
        sampling_seed=args.ssp_seed,
        num_workers=ds_cfg.get("num_workers", 4),
        collate_fn=data_collator,
    )
    first16_idx = ssp_indices[:16]
    first16_labels = [int(base_loader.dataset[i]["labels"]) for i in first16_idx]
    print(f"[SSP][BERT] ckpt_seed={args.ckpt_seed}, ssp_seed={args.ssp_seed}, first16_idx={first16_idx}")
    print(f"[SSP][BERT] first16_labels={first16_labels}")

    num_classes = model_cfg.get("num_classes", ds_cfg.get("num_labels", 2))
    model = create_text_model(model_cfg["name"], num_classes=num_classes).to(device)
    ckpt_path = model_cfg.get("checkpoint", "")
    if ckpt_path and os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        if isinstance(state, dict):
            if "model_state" in state:
                state = state["model_state"]
            elif "state_dict" in state:
                state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        print(f"[SSP][BERT] Loaded checkpoint: {ckpt_path}")
    else:
        if args.train_if_missing:
            print(f"[SSP][BERT] checkpoint missing: {ckpt_path}, running quick fine-tune...")
            train_quick_sst2(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                epochs=args.train_epochs,
                max_steps=args.train_max_steps,
                lr=args.train_lr,
                weight_decay=args.train_weight_decay,
            )
            if ckpt_path:
                os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
                torch.save({"model_state": model.state_dict()}, ckpt_path)
                print(f"[SSP][BERT] Saved quick checkpoint to {ckpt_path}")
        else:
            print(f"[SSP][BERT] checkpoint missing: {ckpt_path}, using random init (结果仅供调试)")

    layer_param_names = build_layer_param_mapping(model)

    layer_names = list(layer_param_names.keys())
    lambda_list = ssp_cfg["lambda_values"] if isinstance(ssp_cfg.get("lambda_values"), (list, tuple)) else [ssp_cfg.get("lambda_values", 1.0)]

    for lam in lambda_list:
        all_scores = []
        for _ in range(num_repeats):
            tmp_scores = compute_layer_scores_text(
                model=model,
                layer_param_names=layer_param_names,
                dataloader=ssp_loader,
                device=device,
                lambda_c=lam,
                max_batches=ssp_cfg.get("num_batches", 8),
            )
            tmp_vals = [tmp_scores[k] for k in layer_param_names.keys()]
            all_scores.append(tmp_vals)
        all_scores = np.asarray(all_scores, dtype=np.float64)
        mean_scores = all_scores.mean(axis=0)
        std_scores = all_scores.std(axis=0)

        enc_indices = []
        enc_scores = []
        for idx, name in enumerate(layer_names):
            if name.startswith("encoder_layer_"):
                enc_indices.append(idx)
                enc_scores.append(mean_scores[idx])
        enc_scores = np.asarray(enc_scores, dtype=np.float64)

        if enc_scores.size >= 3:
            L = enc_scores.shape[0]
            cp = np.zeros(L)
            var = enc_scores.var() + 1e-8
            for k in range(1, L):
                mean1 = enc_scores[:k].mean()
                mean2 = enc_scores[k:].mean()
                cp[k] = (mean1 - mean2) / (var * (1.0 / k + 1.0 / (L - k)))
            mu, sigma = cp.mean(), cp.std()
            thresh = mu + 2 * sigma
            cand = np.where(cp >= thresh)[0]
            if cand.size > 0:
                boundary_enc_idx = int(cand[np.argmax(cp[cand])])
            else:
                boundary_enc_idx = int(np.argmax(cp))
            boundary_idx = enc_indices[boundary_enc_idx]
            boundary_layer = layer_names[boundary_idx]
            cand_layers = list(range(L))
        else:
            z_all = (mean_scores - mean_scores.mean()) / (mean_scores.std() + 1e-8)
            best_global = int(np.argmax(z_all))
            boundary_layer = layer_names[best_global]
            boundary_idx = best_global
            cand_layers = []

        mask_core = [not (name.startswith("head") or name == "other") for name in layer_names]
        core_scores = mean_scores[mask_core] if mask_core else mean_scores
        max_score = float(core_scores.max()) if core_scores.size else float("nan")
        min_score = float(core_scores.min()) if core_scores.size else float("nan")
        mean_score = float(core_scores.mean()) if core_scores.size else float("nan")

        logger.log(
            {
                "ckpt_seed": args.ckpt_seed,
                "ssp_seed": args.ssp_seed,
                "lambda_c": lam,
                "boundary_layer": boundary_layer,
                "boundary_index": boundary_idx,
                "layer_names": layer_names,
                "scores": mean_scores.tolist(),
                "scores_std": std_scores.tolist(),
                "max_score": max_score,
                "min_score": min_score,
                "mean_score": mean_score,
                "num_repeats": num_repeats,
                "candidate_layers": cand_layers,
                "first16_idx": first16_idx,
                "first16_labels": first16_labels,
            }
        )

        fig_path = os.path.join(logger.root, f"boundary_lambda{lam}_ckpt{args.ckpt_seed}_ssp{args.ssp_seed}.png")
        plot_names = [n for n in layer_names if not (n.startswith("head") or n == "other")]
        plot_scores_vals = [s for n, s in zip(layer_names, mean_scores.tolist()) if not (n.startswith("head") or n == "other")]
        plot_boundary_idx = plot_names.index(boundary_layer) if boundary_layer in plot_names else None
        short_labels = [str(i) for i in range(len(plot_names))]
        plot_layer_scores(
            layer_names=plot_names,
            scores=plot_scores_vals,
            boundary_layer=boundary_layer,
            boundary_index=plot_boundary_idx,
            short_labels=short_labels,
            out_path=fig_path,
            title=f"SSP SST-2 BERT (lambda={lam}, ckpt={args.ckpt_seed}, ssp={args.ssp_seed})",
            plot_style="line",
        )
        print(
            f"[SSP][BERT] lambda={lam}, boundary={boundary_layer}, idx={boundary_idx}, "
            f"T_k min={min_score:.3e}, max={max_score:.3e}, mean={mean_score:.3e}, fig={fig_path}"
        )


if __name__ == "__main__":
    main()
