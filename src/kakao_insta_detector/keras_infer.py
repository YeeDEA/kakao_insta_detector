"""Inference with the earlier Keras ``.h5`` model.

Extracted from ``notebooks/parse_which_keras_h5.ipynb``. Kept for provenance —
the shipped final model is the PyTorch one (see ``infer.py``). Requires
TensorFlow, which is not in ``requirements.txt``.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image


def load_model(model_path='final_agent_model.h5'):
    # NOTE: notebook hardcoded MODEL_PATH = 'final_agent_model.h5'; kept as default.
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        # NOTE: notebook silently swallowed load errors (returned None); preserved.
        pass


def parse_which(img_path, model_path='final_agent_model.h5'):
    IMG_SIZE = (224, 224)
    model = load_model(model_path)

    # 1) 이미지 불러오기 및 전처리
    try:
        img = image.load_img(img_path, target_size=IMG_SIZE)
    except FileNotFoundError:
        return

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # 배치를 위한 차원 추가 (1, 224, 224, 3)
    img_array = img_array / 255.0  # 학습 때와 동일하게 정규화 (0~1 사이 값)

    # 2) 모델 예측 (Prediction)
    prediction = model.predict(img_array, verbose=0)
    score = prediction[0][0]  # 0~1 사이의 확률값 추출

    # 3) 결과 판별 (Threshold 0.5)
    # 0에 가까우면 Instagram, 1에 가까우면 KakaoTalk
    if score > 0.5:
        return "kakao"
    else:
        return "insta"
