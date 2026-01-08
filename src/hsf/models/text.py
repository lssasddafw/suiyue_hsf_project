# src/hsf/models/text.py

from typing import Any

import torch.nn as nn
from transformers import AutoModelForSequenceClassification


class BertClassifier(nn.Module):
    """
    简单封装一下 HuggingFace 的 BERT 分类模型。
    """

    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        )

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, **kwargs: Any):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # 返回 logits，外面自己做 loss
        return outputs.logits


def create_text_model(name: str, num_classes: int) -> nn.Module:
    """
    文本模型工厂，目前只支持 bert_base_uncased。
    """
    name = name.lower()
    if name in {"bert_base_uncased", "bert-base-uncased", "bert"}:
        return BertClassifier("bert-base-uncased", num_labels=num_classes)
    raise ValueError(f"Unknown text model name: {name}")
