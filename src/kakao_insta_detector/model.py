"""MobileNetV2 model with the custom binary classifier head.

Extracted from ``notebooks/parse_which.ipynb`` (cell 3). In the notebook,
``device`` was a global; here it lives in this module and ``get_model`` accepts
it as an optional parameter.
"""

import torch
import torch.nn as nn
from torchvision import models

# 1. 디바이스 설정 (GPU 권장)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model(device=device):
    # MobileNetV2 로드
    model = models.mobilenet_v2(weights='IMAGENET1K_V1')

    # Feature Extractor 고정 (Freeze)
    for param in model.features.parameters():
        param.requires_grad = False

    # Classifier 헤드 교체 (FBI Custom Head)
    # MobileNetV2의 classifier는 [dropout -> linear] 구조임
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, 64),
        nn.ReLU(),
        nn.Linear(64, 1)  # 이진 분류이므로 출력 1개
    )
    return model.to(device)
