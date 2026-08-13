"""Single-image inference with the trained PyTorch model.

Extracted from ``notebooks/parse_which.ipynb`` (cell 6). Logic preserved as-is:
sigmoid probability, threshold 0.5, 0 = Instagram DM / 1 = KakaoTalk.
"""

import torch
from PIL import Image
from torchvision import transforms

from .model import device, get_model


def predict_image(image_path, model_path):
    # 1. 모델 구조 준비 및 가중치 로드
    model = get_model()
    # NOTE: notebook used torch.load(model_path) directly; map_location added
    # nowhere — loading a CUDA-saved state dict on CPU-only machines relies on
    # the state dict having been saved from parameters already on the device.
    model.load_state_dict(torch.load(model_path))
    model.eval()  # 평가 모드 (Dropout 해제 등)

    # 2. 이미지 전처리 (Validation Transform과 동일해야 함)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0).to(device)  # Batch 차원 추가
    except:
        print("이미지를 찾을 수 없습니다.")
        return

    # 3. 예측
    with torch.no_grad():
        output = model(image)
        prob = torch.sigmoid(output).item()  # 0~1 확률 변환

    # 4. 결과 해석 (0: Insta, 1: Kakao)
    if prob > 0.5:
        print(f"결과: KakaoTalk (신뢰도: {prob*100:.2f}%)")
    else:
        print(f"결과: Instagram DM (신뢰도: {(1-prob)*100:.2f}%)")
    return prob
