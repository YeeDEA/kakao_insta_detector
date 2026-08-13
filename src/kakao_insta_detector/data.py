"""Dataset and file indexing.

Extracted from ``notebooks/parse_which.ipynb`` (cell 1). The same folder-walk
indexing also appears in ``인스타_카카오 분류모델.ipynb`` and
``classifier_5fold_improved.ipynb``.
"""

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


# 3. 커스텀 데이터셋 클래스 (EvidenceDataset)
class EvidenceDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        # 라벨 인코딩 (알파벳 순서: insta=0, kakao=1)
        self.label_map = {'insta': 0, 'kakao': 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['filepath']
        label_str = row['label']

        # 이미지 로드 (RGB)
        image = Image.open(img_path).convert('RGB')

        # 라벨 변환
        label = self.label_map[label_str]

        # 전처리 적용
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


def build_file_dataframe(data_dir):
    """Walk ``data_dir`` and index images: folder name is the label (kakao/insta).

    In the notebook this was top-level code with ``DATA_DIR = './'`` (the Colab
    working directory); here the directory is a parameter.
    """
    # 4. 데이터 프레임 생성 (파일 리스트 확보)
    filepaths = []
    labels = []
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(root, file)
                label = os.path.basename(root)
                filepaths.append(path)
                labels.append(label)

    full_df = pd.DataFrame({'filepath': filepaths, 'label': labels})
    return full_df
