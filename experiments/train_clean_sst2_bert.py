# experiments/train_clean_sst2_bert.py
#
    # Save best (Trainer has already loaded the best model)

import argparse
import os
import inspect
import random
from typing import Dict, Optional

import numpy as np
import torch
import yaml
from datasets import load_dataset
import transformers
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    default_data_collator,
    set_seed as hf_set_seed,
)
from transformers.utils.versions import require_version

# Some older transformers wheels don't re-export Trainer/TrainingArguments from the top-level.
# Fallback to the module path to avoid ImportError while still failing fast if the classes truly don't exist.
try:
    from transformers import Trainer, TrainingArguments
except ImportError:
    from transformers.trainer import Trainer  # type: ignore
    from transformers.training_args import TrainingArguments  # type: ignore
from hsf.utils.logging import ExperimentLogger


def _ckpt_name(model_name: str, dataset_name: str, seed: int) -> str:
    key = (model_name.lower(), dataset_name.lower())
    mapping = {
        ("bert-base-uncased", "sst2"): f"ckpt_bert_base_sst2_seed{seed}.pth",
    }
    return mapping.get(key, f"ckpt_{model_name.lower()}_{dataset_name.lower()}_seed{seed}.pth")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean fine-tune BERT-base on SST-2")
    p.add_argument("--config", type=str, default="configs/clean_sst2_bert_base.yaml")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out_dir", type=str, default=None, help="Override output dir; default from config")
    return p.parse_args()


def prepare_data(tokenizer: BertTokenizerFast, max_seq_len: int, cache_dir: Optional[str] = None):
    ds = load_dataset("glue", "sst2", cache_dir=cache_dir)

    def preprocess(examples):
        return tokenizer(
            examples["sentence"],
            truncation=True,
            max_length=max_seq_len,
            padding="max_length",
        )

    tokenized = ds.map(preprocess, batched=True, remove_columns=["sentence"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch")
    return tokenized["train"], tokenized["validation"]


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)
    require_version("transformers>=4.35.0", "Trainer features require transformers>=4.35.0.")
    require_version("accelerate>=0.26.0", "The HF Trainer needs accelerate>=0.26.0; run pip install 'accelerate>=0.26.0'.")

    model_cfg: Dict = cfg["model"]
    ds_cfg: Dict = cfg["dataset"]
    train_cfg: Dict = cfg["training"]
    exp_cfg: Dict = cfg["experiment"]
    out_dir = args.out_dir or os.path.join(exp_cfg["output_dir"], f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    logger = ExperimentLogger(base_dir=out_dir, prefix=f"seed{seed}")

    def _resolve_local_model_dir(base_path: str) -> str:
        required_any_model = ["pytorch_model.bin", "model.safetensors"]
        required_tokenizer = ["tokenizer.json", "vocab.txt"]
        required_other = ["config.json"]
        if not os.path.isdir(base_path):
            raise FileNotFoundError(f"Configured model.local_path={base_path!r} not found.")
        for root, _, files in os.walk(base_path):
            has_model = any(f in files for f in required_any_model)
            has_tokenizer = any(f in files for f in required_tokenizer)
            has_config = "config.json" in files
            if has_model and has_tokenizer and has_config:
                return root
        raise FileNotFoundError(
            f"Could not find model files under {base_path!r}. "
            "Expecting config.json + (pytorch_model.bin or model.safetensors) + (tokenizer.json or vocab.txt)."
        )

    model_id = model_cfg.get("local_path") or model_cfg["name"]
    model_cache = model_cfg.get("cache_dir")
    use_local_only = model_cfg.get("local_path") is not None
    if use_local_only:
        model_id = _resolve_local_model_dir(model_id)

    tokenizer = BertTokenizerFast.from_pretrained(
        model_id,
        cache_dir=model_cache,
        local_files_only=use_local_only,
    )
    train_ds, val_ds = prepare_data(
        tokenizer,
        max_seq_len=ds_cfg.get("max_seq_length", 128),
        cache_dir=ds_cfg.get("cache_dir"),
    )

    model = BertForSequenceClassification.from_pretrained(
        model_id,
        num_labels=model_cfg["num_labels"],
        cache_dir=model_cache,
        local_files_only=use_local_only,
    )

    # 兼容旧版 transformers：用策略枚举确保 save/eval 策略匹配
    num_epochs = int(train_cfg.get("epochs", 3))
    train_bs = int(train_cfg.get("batch_size", 32))
    lr = float(train_cfg.get("lr", 2e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))

    warmup_steps = int(warmup_ratio * max(1, len(train_ds) // train_bs))

    # evaluation_strategy 在较新版本存在，4.57 则使用 eval_strategy
    sig = inspect.signature(TrainingArguments.__init__)
    eval_key = "evaluation_strategy" if "evaluation_strategy" in sig.parameters else "eval_strategy"

    training_args_kwargs = dict(
        output_dir=out_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=train_bs,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        seed=seed,
        logging_dir=os.path.join(out_dir, "logs"),
        data_seed=seed,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        save_total_limit=2,  # keep best + last
    )
    training_args_kwargs[eval_key] = "epoch"

    training_args = TrainingArguments(**training_args_kwargs)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        acc = (preds == labels).mean()
        return {"eval_accuracy": acc}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )

    train_result = trainer.train()
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_ds)
    trainer.save_metrics("train", metrics)

    eval_metrics = trainer.evaluate()
    trainer.save_metrics("eval", eval_metrics)

    dataset_name = ds_cfg.get("name", "sst2")
    ckpt_name = _ckpt_name(model_cfg["name"], dataset_name, seed)

    # Save best (Trainer has already loaded the best model)
    best_path = os.path.join(out_dir, ckpt_name)
    torch.save({"state_dict": trainer.model.state_dict(), "seed": seed}, best_path)
    print(f"[Checkpoint] Saved best to {best_path}")
    logger.log({"event": "save_best", "path": best_path, "seed": seed, "eval_accuracy": eval_metrics.get("eval_accuracy")})

    # Save last: prefer the final checkpoint dir; otherwise fall back to current model weights
    last_ckpt = os.path.join(out_dir, f"checkpoint-{trainer.state.global_step}")
    last_path = os.path.join(out_dir, "last.pth")
    if os.path.isdir(last_ckpt):
        last_model = BertForSequenceClassification.from_pretrained(last_ckpt)
        torch.save({"state_dict": last_model.state_dict(), "seed": seed}, last_path)
    else:
        torch.save({"state_dict": trainer.model.state_dict(), "seed": seed}, last_path)

    # Reload best to ensure readability and emit required log line
    _ = torch.load(best_path, map_location="cpu")
    print(f"[Checkpoint] Loaded checkpoint: {best_path}")
    logger.log({"event": "loaded_checkpoint", "path": best_path, "seed": seed})

    logger.log({"eval_accuracy": eval_metrics.get("eval_accuracy", None), "seed": seed})


if __name__ == "__main__":
    main()
