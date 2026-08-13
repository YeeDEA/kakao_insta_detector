"""Training: per-epoch loops, Stratified K-Fold cross-validation, final full-data retrain.

Extracted from ``notebooks/parse_which.ipynb`` (cells 3, 4 and 5). The K-Fold
and final-training cells were top-level notebook code; they are wrapped here as
``run_kfold`` and ``train_final_model`` with the notebook's hyperparameters as
defaults.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm  # 진행상황 바 표시용

from .data import EvidenceDataset
from .model import device as default_device, get_model
from .transforms import get_train_transform, get_val_transform

# 2. 하이퍼파라미터 설정 (notebook values)
BATCH_SIZE = 8
EPOCHS = 30
K_FOLDS = 5
LEARNING_RATE = 0.0005


# 학습 루프 함수
def train_one_epoch(model, loader, criterion, optimizer, device=default_device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).unsqueeze(1)  # shape 맞추기 [batch, 1]

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)  # Logits vs Labels
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 정확도 계산 (Sigmoid 적용 후 0.5 기준)
        preds = torch.sigmoid(outputs) > 0.5
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / len(loader), correct / total


# 검증 루프 함수
def validate(model, loader, criterion, device=default_device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            preds = torch.sigmoid(outputs) > 0.5
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / len(loader), correct / total


def run_kfold(full_df, k_folds=K_FOLDS, epochs=EPOCHS, batch_size=BATCH_SIZE,
              learning_rate=LEARNING_RATE):
    """5-fold Stratified cross-validation (notebook cell 4)."""
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
    fold_accuracies = []

    print("\n[Phase 1] 교차 검증 시작...")

    train_transform = get_train_transform()
    val_transform = get_val_transform()

    # 라벨 데이터(y) 추출 (Split을 위해 필요)
    y_labels = [1 if l == 'kakao' else 0 for l in full_df['label']]

    for fold, (train_idx, val_idx) in enumerate(skf.split(full_df, y_labels)):
        print(f"\n--- Fold {fold + 1}/{k_folds} ---")

        # 1. 데이터 분할
        train_sub = full_df.iloc[train_idx].reset_index(drop=True)
        val_sub = full_df.iloc[val_idx].reset_index(drop=True)

        # 2. Dataset & DataLoader 생성
        train_ds = EvidenceDataset(train_sub, transform=train_transform)
        val_ds = EvidenceDataset(val_sub, transform=val_transform)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        # 3. 모델 초기화
        model = get_model()
        # BCEWithLogitsLoss: Sigmoid가 내장된 Loss (수치적으로 더 안정적)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.classifier.parameters(), lr=learning_rate)

        # 4. 학습 (Early Stopping 간단 구현)
        best_acc = 0.0
        patience = 5
        trigger = 0

        for epoch in range(epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc = validate(model, val_loader, criterion)

            # 진행상황 출력 (5번마다)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

            # Best Score 저장
            if val_acc > best_acc:
                best_acc = val_acc
                trigger = 0
            else:
                trigger += 1
                if trigger >= patience:
                    print(f"Early Stopping at epoch {epoch+1}")
                    break

        print(f"Fold {fold+1} Best Accuracy: {best_acc*100:.2f}%")
        fold_accuracies.append(best_acc)

    print(f"\n평균 정확도: {np.mean(fold_accuracies)*100:.2f}%")
    return fold_accuracies


def train_final_model(full_df, save_path='final_agent_model_pytorch.pth',
                      final_epochs=20, batch_size=BATCH_SIZE,
                      learning_rate=LEARNING_RATE):
    """Retrain on the full dataset and save the state dict (notebook cell 5)."""
    print("\n[Phase 2] 최종 모델 생성 (전체 데이터 학습)...")

    # 1. 전체 데이터셋 로더 (Shuffle True)
    full_dataset = EvidenceDataset(full_df, transform=get_train_transform())  # Train transform 사용
    full_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)

    # 2. 모델 재초기화
    final_model = get_model()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(final_model.classifier.parameters(), lr=learning_rate)

    # 3. 학습 (Validation 없이 고정 Epoch)
    for epoch in tqdm(range(final_epochs), desc="Final Training"):
        train_loss, train_acc = train_one_epoch(final_model, full_loader, criterion, optimizer)

    # 4. 모델 저장 (state_dict 저장 방식이 용량 효율적)
    torch.save(final_model.state_dict(), save_path)

    print(f"\n[Mission Complete] 최종 모델 저장 완료: {save_path}")
    return final_model
