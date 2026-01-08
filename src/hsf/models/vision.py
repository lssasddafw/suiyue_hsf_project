# src/hsf/models/vision.py

from typing import Optional

import torch
import torch
import torch.nn as nn
import torchvision.models as tv_models

# 部分 Windows / CPU 环境下 torchvision 的自定义算子（如 nms）未编译，会在导入时抛出
# “operator torchvision::nms does not exist”。这里预注册一个空实现，避免导入时报错。
try:
    _ = torch.ops.torchvision.nms
except (AttributeError, RuntimeError):
    from torch.library import Library

    lib = Library("torchvision", "DEF")
    lib.define("nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor")

    def _fake_nms(boxes, scores, iou_threshold):
        return torch.empty((0,), device=boxes.device, dtype=torch.int64)

    lib.impl("nms", _fake_nms, "CPU")
    if torch.cuda.is_available():
        lib.impl("nms", _fake_nms, "CUDA")


class SimpleCNN(nn.Module):
    """
    轻量 CNN，默认用于 FEMNIST（1x28x28）。
    如需在 CIFAR-10 (3x32x32) 使用，设 in_channels=3。
    末尾加 AdaptiveAvgPool2d(7x7)，兼容 28/32 的输入尺寸，对应 64*7*7 线性层。
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            # 输入: [B, in_channels, H, W]
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 把空间维统一到 7x7，兼容 28x28 (原 7x7) 和 32x32 (原 8x8)
            nn.AdaptiveAvgPool2d((7, 7)),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def _create_simplecnn(num_classes: int) -> nn.Module:
    """SimpleCNN（1 通道，FEMNIST）"""
    model = SimpleCNN(in_channels=1, num_classes=num_classes)
    return model


def _create_simplecnn_cifar(num_classes: int) -> nn.Module:
    """SimpleCNN（3 通道，CIFAR-10/32x32）"""
    model = SimpleCNN(in_channels=3, num_classes=num_classes)
    return model


def _create_resnet18(num_classes: int) -> nn.Module:
    model = tv_models.resnet18(weights=None)
    in_feat = model.fc.in_features
    model.fc = nn.Linear(in_feat, num_classes)
    return model


def _create_vgg16(num_classes: int) -> nn.Module:
    model = tv_models.vgg16(weights=None)
    in_feat = model.classifier[-1].in_features
    classifier = list(model.classifier.children())
    classifier[-1] = nn.Linear(in_feat, num_classes)
    model.classifier = nn.Sequential(*classifier)
    return model


def _create_vit_b16(num_classes: int) -> nn.Module:
    try:
        model = tv_models.vit_b_16(weights=None)
    except AttributeError:
        raise RuntimeError(
            "torchvision.vit_b_16 不存在，请升级 torchvision 或改用自定义 ViT。"
        )
    in_feat = model.heads.head.in_features
    model.heads.head = nn.Linear(in_feat, num_classes)
    return model


def create_model(name: str, num_classes: int) -> nn.Module:
    """
    Vision 模型工厂。
    支持:
      - simplecnn: 1x28x28 输入的轻量 CNN（FEMNIST）
      - simplecnn_cifar: 3x32x32 输入的轻量 CNN（CIFAR-10）
      - resnet18: CIFAR-10/100 标准 backbone
      - vgg16 : CIFAR-100 / 对照实验
      - vit_b16 / vit_b_16 / vit-b16: Tiny-ImageNet 等复杂视图
    """
    name = name.lower()
    if name == "simplecnn":
        return _create_simplecnn(num_classes)
    if name == "simplecnn_cifar":
        return _create_simplecnn_cifar(num_classes)
    if name == "resnet18":
        return _create_resnet18(num_classes)
    if name == "vgg16":
        return _create_vgg16(num_classes)
    if name in ("vit_b16", "vit_b_16", "vit-b16"):
        return _create_vit_b16(num_classes)

    raise ValueError(f"Unknown vision model name: {name}")
