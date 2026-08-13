"""Folder-level confidence evaluation and distribution plot.

Extracted from ``notebooks/classifier_eval_confidence.ipynb``. This notebook
defined its own ``get_model`` with ``weights=None`` (structure only, since
trained weights are loaded on top); that variant is preserved here as
``get_eval_model``.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# 1. 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# [중요] 학습 코드와 동일한 모델 구조 정의 (MobileNetV2)
def get_eval_model():
    # 1. MobileNetV2 구조 불러오기
    # (이미 학습된 가중치를 덮어씌울 것이므로 초기 weights는 None으로 해도 무방하지만 구조는 같아야 함)
    model = models.mobilenet_v2(weights=None)

    # 2. Classifier 헤드 교체 (학습 코드와 100% 동일해야 함)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, 64),
        nn.ReLU(),
        nn.Linear(64, 1)  # 이진 분류 출력 1개
    )
    return model


# 2. 폴더 분석 및 데이터 수집 함수
def evaluate_folders(kakao_dir, insta_dir, model_path):
    # 모델 초기화
    model = get_eval_model()

    # 가중치 로드
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"모델 가중치 로드 성공: {model_path}")
        except Exception as e:
            print(f"모델 로드 실패: {e}")
            return [], []
    else:
        print(f"모델 파일을 찾을 수 없습니다: {model_path}")
        return [], []

    model.to(device)
    model.eval()  # 평가 모드 전환

    # 전처리 (Validation Transform과 동일)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    kakao_probs = []  # 실제 카톡 사진들의 '카톡일 확률'
    insta_probs = []  # 실제 인스타 사진들의 '카톡일 확률'

    print(">>> 이미지 분석 시작...")

    # (1) Kakao 폴더 분석
    if os.path.exists(kakao_dir):
        files = [f for f in os.listdir(kakao_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for file in files:
            path = os.path.join(kakao_dir, file)
            try:
                img = Image.open(path).convert('RGB')
                input_tensor = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(input_tensor)
                    prob = torch.sigmoid(output).item()  # 0(인스타) ~ 1(카톡)
                    kakao_probs.append(prob)
            except Exception as e:
                print(f"Error: {file} - {e}")
    else:
        print(f"경고: {kakao_dir} 폴더가 없습니다.")

    # (2) Insta 폴더 분석
    if os.path.exists(insta_dir):
        files = [f for f in os.listdir(insta_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for file in files:
            path = os.path.join(insta_dir, file)
            try:
                img = Image.open(path).convert('RGB')
                input_tensor = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(input_tensor)
                    prob = torch.sigmoid(output).item()
                    insta_probs.append(prob)
            except Exception as e:
                print(f"Error: {file} - {e}")
    else:
        print(f"경고: {insta_dir} 폴더가 없습니다.")

    return kakao_probs, insta_probs


# 3. 시각화 (Pyplot)
def plot_distribution(kakao_probs, insta_probs):
    plt.figure(figsize=(12, 6))

    # 0~1 사이를 20개 구간으로 나눔
    bins = np.linspace(0, 1, 21)

    # 실제 Kakao 이미지 분포 (노란색) -> 1.0(오른쪽)에 가까워야 함
    plt.hist(kakao_probs, bins, alpha=0.7, label='Actual Kakao Images', color='#FEE500', edgecolor='black')

    # 실제 Insta 이미지 분포 (보라색/파란색) -> 0.0(왼쪽)에 가까워야 함
    plt.hist(insta_probs, bins, alpha=0.7, label='Actual Insta Images', color='#C13584', edgecolor='black')

    # 기준선 (0.5)
    plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Boundary (0.5)')

    plt.title('Kakao vs Insta Classification Confidence', fontsize=16, fontweight='bold')
    plt.xlabel('Probability of being KakaoTalk (0=Insta, 1=Kakao)', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()
