# kakao-insta-detector — 스크린샷 출처 분류기

카카오톡 vs 인스타그램 스크린샷을 판별하는 이진 분류기(MobileNetV2 전이학습). oTP OCR 파이프라인의 분기 판별 모듈.
K-fold 교차검증 평균 ~97%, 최종 모델 `final_agent_model_pytorch.pth` (YeeDEA/kakao_insta_detector 레포에 업로드됨).

**작업 기간: 2025-11-27 ~ 2025-12-03** (파일 작성 시각 기준)

| 파일 | 원본 파일명 | 작성일 | 내용 |
|---|---|---|---|
| `인스타_카카오 분류모델.ipynb` | (동일) | 2025-11-27 | MobileNetV2 10-Fold 교차검증 학습 |
| `classifier_5fold_improved.ipynb` | A/Untitled20.ipynb | 2025-11-28 | 5-Fold 개선판 + 추론 |
| `parse_which_keras_h5.ipynb` | A/Untitled21.ipynb | 2025-11-30 | 추론 함수 (Keras h5 버전) |
| `parse_which.ipynb` | (동일) | 2025-12-02 | 5-Fold 학습(96.79%) → 전체 재학습 → .pth 저장 + 단일 이미지 추론 |
| `classifier_eval_confidence.ipynb` | A/Untitled25.ipynb | 2025-12-03 | 성능 평가·신뢰도 분포 시각화 |
