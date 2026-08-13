# kakao-insta-detector

A MobileNetV2 binary classifier that tells KakaoTalk screenshots apart from Instagram DM screenshots. It is the routing module of the [oTP OCR pipeline](https://github.com/YeeDEA/otp-ai2): incoming chat screenshots first pass through this classifier, and the result decides which platform-specific OCR parser handles the image downstream.

```
screenshot ──> kakao-insta-detector ──┬── "Kakao" ──> KakaoTalk OCR parser
        (MobileNetV2, sigmoid > 0.5)  └── "Insta" ──> Instagram DM OCR parser
```

The final trained weights are shipped in this repo as `final_agent_model_pytorch.pth`.

## Repository structure

```
kakao-insta-detector/
├── notebooks/                  # original Colab experiments (unchanged)
│   ├── parse_which.ipynb                 # final PyTorch pipeline (CV → retrain → save → infer)
│   ├── classifier_eval_confidence.ipynb  # confidence evaluation of the shipped weights
│   ├── classifier_5fold_improved.ipynb   # 5-fold Keras improvement
│   ├── parse_which_keras_h5.ipynb        # Keras .h5 inference
│   └── 인스타_카카오 분류모델.ipynb        # first 10-fold Keras attempt
├── src/kakao_insta_detector/   # the same code extracted into importable modules
│   ├── data.py         # file indexing + EvidenceDataset      (parse_which.ipynb)
│   ├── transforms.py   # train/val transforms                 (parse_which.ipynb)
│   ├── model.py        # MobileNetV2 + custom head            (parse_which.ipynb)
│   ├── train.py        # epoch loops, k-fold CV, final retrain (parse_which.ipynb)
│   ├── infer.py        # single-image prediction              (parse_which.ipynb)
│   ├── eval.py         # folder evaluation + confidence plot  (classifier_eval_confidence.ipynb)
│   └── keras_infer.py  # legacy Keras .h5 inference           (parse_which_keras_h5.ipynb)
├── scripts/
│   ├── train.py        # CLI: k-fold CV + final retrain
│   └── predict.py      # CLI: classify one screenshot
├── assets/  docs/  requirements.txt  LICENSE
```

The notebooks are the original Colab experiments; `src/` is the same code extracted into importable modules (Colab-specific bits like `!pip` removed, paths turned into parameters — logic unchanged).

## Results

5-fold cross-validation on the screenshot dataset (61 images: 31 Kakao / 30 Insta), as printed in `notebooks/parse_which.ipynb`:

| Fold | Best val accuracy |
|---|---|
| 1 | 92.31% |
| 2 | 91.67% |
| 3 | 100.00% |
| 4 | 100.00% |
| 5 | 100.00% |
| **Mean** | **96.79%** |

A post-hoc confidence evaluation (`notebooks/classifier_eval_confidence.ipynb`) on 30 Kakao + 30 Insta images with the shipped weights gives mean confidence of 92.74% (Kakao) and 96.94% (Insta), with a clean separation around the 0.5 decision boundary:

![Classification confidence distribution](assets/confidence_distribution.png)

## Training

The project went through three iterations:

1. **10-fold, Keras** (`notebooks/인스타_카카오 분류모델.ipynb`) — with only ~61 images, 10-fold validation splits were tiny and results were unstable: mean accuracy 59.29%.
2. **5-fold, improved** (`notebooks/classifier_5fold_improved.ipynb`, `notebooks/parse_which_keras_h5.ipynb`) — larger validation folds and a cleaned-up pipeline, plus an h5-based inference function.
3. **5-fold, PyTorch, final** (`notebooks/parse_which.ipynb`) — the version that produced the 96.79% number above, then retrained on the *full* dataset for a fixed 20 epochs and saved the state dict to `final_agent_model_pytorch.pth`.

Model: `torchvision` MobileNetV2 with ImageNet weights, feature extractor frozen, classifier head replaced with `Dropout(0.3) → Linear(1280, 64) → ReLU → Linear(64, 1)`, trained with `BCEWithLogitsLoss` and Adam (classifier parameters only), early stopping during cross-validation.

## Inference

```python
model = get_model()  # MobileNetV2 + custom head — src/kakao_insta_detector/model.py
model.load_state_dict(torch.load("final_agent_model_pytorch.pth"))
model.eval()
prob = torch.sigmoid(model(preprocess(Image.open("shot.png").convert("RGB")).unsqueeze(0))).item()
print("Kakao" if prob > 0.5 else "Insta", prob)
```

`preprocess` is the standard ImageNet transform: resize to 224×224, `ToTensor`, normalize with `[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`. The full `predict_image()` helper lives in `src/kakao_insta_detector/infer.py` (originally in `notebooks/parse_which.ipynb`), or from the command line:

```
python scripts/predict.py path/to/screenshot.png --model final_agent_model_pytorch.pth
```

## Data note

The training/evaluation dataset consists of screenshots of real KakaoTalk and Instagram conversations. Because these contain private messages, **the dataset is not included in this repository** and notebook outputs that displayed sample images have been cleared. Only aggregate metrics and the anonymized confidence-distribution plot are published.

## File guide

| File | Purpose |
|---|---|
| `notebooks/parse_which.ipynb` | Final pipeline: 5-fold CV (96.79%) → full retrain → save `.pth` → single-image inference |
| `notebooks/classifier_eval_confidence.ipynb` | Evaluation of the shipped weights; confidence-distribution plot |
| `notebooks/classifier_5fold_improved.ipynb` | 5-fold improvement over the first 10-fold attempt, with inference |
| `notebooks/parse_which_keras_h5.ipynb` | Inference function for the earlier Keras `.h5` model |
| `notebooks/인스타_카카오 분류모델.ipynb` | First attempt: MobileNetV2 with 10-fold CV (Keras) |
| `final_agent_model_pytorch.pth` | Final trained weights (state dict) |
| `assets/confidence_distribution.png` | Confidence histogram used above |
| `docs/README.ko.md` | Original Korean notes with per-file provenance |

### Provenance

These notebooks were written on Google Colab and organized later; original filenames and dates are preserved below. **Work period: Nov 27 – Dec 3, 2025.**

| File | Original name | Date |
|---|---|---|
| `인스타_카카오 분류모델.ipynb` | (same) | 2025-11-27 |
| `classifier_5fold_improved.ipynb` | `Untitled20.ipynb` | 2025-11-28 |
| `parse_which_keras_h5.ipynb` | `Untitled21.ipynb` | 2025-11-30 |
| `parse_which.ipynb` | (same) | 2025-12-02 |
| `classifier_eval_confidence.ipynb` | `Untitled25.ipynb` | 2025-12-03 |

## Reproducing

The notebooks are Colab-oriented (T4 GPU). To retrain, open `notebooks/parse_which.ipynb` in Colab, point the dataset paths at your own two folders of screenshots (`kakao/`, `insta/`), and run top to bottom — or locally: `python scripts/train.py --data-dir <folder containing kakao/ and insta/>`. Inference with the shipped weights needs only `torch`, `torchvision`, and `Pillow` (see `requirements.txt`).

## Limitations & future work

- The dataset is small (~61 images), so the cross-validation numbers carry high variance — fold accuracies range from 91.67% to 100%.
- Both classes are Korean-language mobile screenshots; light/dark themes, other locales, and tablet layouts are untested.
- The classifier only routes between two platforms; adding an "other/unknown" rejection class would make the OCR pipeline more robust.

## License

MIT — see [LICENSE](LICENSE).
