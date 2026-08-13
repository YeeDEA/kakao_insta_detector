"""Image preprocessing / augmentation pipelines.

Extracted from ``notebooks/parse_which.ipynb`` (cell 2). ``IMG_SIZE = 224`` was
a notebook-level hyperparameter; it is kept as the default here.
"""

from torchvision import transforms

IMG_SIZE = 224


def get_train_transform(img_size=IMG_SIZE):
    # 학습용 증강 (Train Transform)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(5),        # 미세 회전
        transforms.RandomAffine(             # 이동 및 줌
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1)
        ),
        transforms.ColorJitter(brightness=0.1),  # 밝기 변화
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet 표준 정규화
    ])


def get_val_transform(img_size=IMG_SIZE):
    # 검증/테스트용 (Val Transform) - 원본 유지
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
