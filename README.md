# kakao-insta-detector

A MobileNetV2 binary classifier that tells a KakaoTalk screenshot from an Instagram DM screenshot. It is the routing module of the [oTP OCR pipeline](https://github.com/YeeDEA/otp-ai2): every incoming chat screenshot passes through it first, and the result decides which platform-specific OCR parser handles the image downstream. One sigmoid output, trained weights included.

*Work period: Nov 27 – Dec 3, 2025, in Google Colab. The weights were pushed here on Dec 4, 2025; the notebooks, modules and CLIs were published Aug 2026, when those notebooks were reorganized into this repository — so the git history starts at that import, not at the work. File-by-file mapping in [Provenance](#provenance).*

```
screenshot ──> kakao-insta-detector ──┬── "Kakao" ──> KakaoTalk OCR parser
        (MobileNetV2, sigmoid > 0.5)  └── "Insta" ──> Instagram DM OCR parser
```

`final_agent_model_pytorch.pth` in the repo root is the finished model: MobileNetV2 retrained on the full dataset, saved as a state dict. Nothing to download first, nothing to train.

## Use it

```python
from kakao_insta_detector.infer import predict_image

prob = predict_image("shot.png", "final_agent_model_pytorch.pth")
# prob > 0.5 -> KakaoTalk, otherwise Instagram DM
```

`predict_image()` returns the sigmoid probability and prints the verdict with a confidence percentage in Korean. It lives in `src/kakao_insta_detector/infer.py`, and originally in `notebooks/parse_which.ipynb`. From a shell:

```
python scripts/predict.py path/to/screenshot.png --model final_agent_model_pytorch.pth
```

Spelled out, without the helper:

```python
model = get_model()  # MobileNetV2 + custom head — src/kakao_insta_detector/model.py
model.load_state_dict(torch.load("final_agent_model_pytorch.pth"))
model.eval()
prob = torch.sigmoid(model(preprocess(Image.open("shot.png").convert("RGB")).unsqueeze(0))).item()
print("Kakao" if prob > 0.5 else "Insta", prob)
```

`preprocess` is the standard ImageNet transform: resize to 224×224, `ToTensor`, normalize with `[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`. Inference needs `torch`, `torchvision` and `Pillow`, nothing else. See `requirements.txt`.

## Accuracy, and how far to trust it

5-fold cross-validation on the screenshot dataset (61 images: 31 Kakao / 30 Insta), as printed in `notebooks/parse_which.ipynb`:

| Fold | Best val accuracy |
|---|---|
| 1 | 92.31% |
| 2 | 91.67% |
| 3 | 100.00% |
| 4 | 100.00% |
| 5 | 100.00% |
| **Mean** | **96.79%** |

Three of those five folds are exactly 100%, on validation splits of roughly a dozen images each. That is worth reading carefully rather than at face value. Screenshots captured from the same conversation are near-duplicates of one another, and the folds are split per image, with no grouping by source conversation. A near-duplicate of a validation image can therefore sit in the same fold's training set and inflate the score by an unknown amount. **Read 96.79% as an upper bound.** Pinning down the real number would take a held-out set drawn from conversations that appear nowhere in training. That set was never built.

A post-hoc confidence evaluation (`notebooks/classifier_eval_confidence.ipynb`) on 30 Kakao + 30 Insta images with the shipped weights gives mean confidence of 92.74% (Kakao) and 96.94% (Insta), with a clean separation around the 0.5 decision boundary:

![Classification confidence distribution](assets/confidence_distribution.png)

## Three passes to get there

1. **10-fold, Keras** (`notebooks/인스타_카카오 분류모델.ipynb`) — with only ~61 images, 10-fold validation splits were tiny and results were unstable: mean accuracy 59.29%.
2. **5-fold, improved** (`notebooks/classifier_5fold_improved.ipynb`, `notebooks/parse_which_keras_h5.ipynb`) — larger validation folds and a cleaned-up pipeline, plus an h5-based inference function.
3. **5-fold, PyTorch, final** (`notebooks/parse_which.ipynb`) — the version that produced the 96.79% number above, then retrained on the *full* dataset for a fixed 20 epochs and saved the state dict to `final_agent_model_pytorch.pth`.

The model itself: `torchvision` MobileNetV2 with ImageNet weights, feature extractor frozen, classifier head replaced with `Dropout(0.3) → Linear(1280, 64) → ReLU → Linear(64, 1)`, trained with `BCEWithLogitsLoss` and Adam over the classifier parameters only, early stopping during cross-validation.

## What's in the repo

```
kakao-insta-detector/
├── final_agent_model_pytorch.pth   # the shipped weights (state dict)
├── notebooks/                      # the original Colab experiments, untouched
│   ├── parse_which.ipynb                 # final pipeline: 5-fold CV (96.79%) → full retrain
│   │                                     #   → save .pth → single-image inference
│   ├── classifier_eval_confidence.ipynb  # evaluation of the shipped weights; confidence plot
│   ├── classifier_5fold_improved.ipynb   # 5-fold improvement on the first attempt, with inference
│   ├── parse_which_keras_h5.ipynb        # inference function for the earlier Keras .h5 model
│   └── 인스타_카카오 분류모델.ipynb        # first attempt: MobileNetV2, 10-fold CV, Keras
├── src/kakao_insta_detector/       # the same code, pulled out into importable modules
│   ├── data.py         # file indexing + EvidenceDataset       (parse_which.ipynb)
│   ├── transforms.py   # train/val transforms                  (parse_which.ipynb)
│   ├── model.py        # MobileNetV2 + custom head             (parse_which.ipynb)
│   ├── train.py        # epoch loops, k-fold CV, final retrain (parse_which.ipynb)
│   ├── infer.py        # single-image prediction               (parse_which.ipynb)
│   ├── eval.py         # folder evaluation + confidence plot   (classifier_eval_confidence.ipynb)
│   └── keras_infer.py  # legacy Keras .h5 inference            (parse_which_keras_h5.ipynb)
├── scripts/
│   ├── train.py        # CLI: k-fold CV + final retrain
│   └── predict.py      # CLI: classify one screenshot
├── assets/confidence_distribution.png   # the confidence histogram shown above
├── docs/README.ko.md   # the original Korean notes, with per-file provenance
└── requirements.txt  LICENSE
```

Everything in `src/` was lifted straight out of the notebooks: `!pip` cells and other Colab-specific bits dropped, hard-coded paths turned into parameters, and no change to what the code does. The notebooks themselves are left as they were.

## Retraining

Retraining assumes Colab with a T4 GPU. Open `notebooks/parse_which.ipynb`, point the dataset paths at your own two folders of screenshots (`kakao/`, `insta/`), and run top to bottom. Locally that is one command:

```
python scripts/train.py --data-dir <folder containing kakao/ and insta/>
```

## The dataset isn't here

Training and evaluation used screenshots of real KakaoTalk and Instagram conversations. Those contain private messages, so **the dataset is not included in this repository**, and notebook outputs that displayed sample images have been cleared. What is published is the aggregate metrics and the anonymized confidence-distribution plot.

## Known limits

- 61 images is small, so the cross-validation numbers carry high variance. Fold accuracies range from 91.67% to 100%.
- The folds are not grouped by source conversation, so near-duplicate screenshots can straddle a fold boundary. See the caveat under [Accuracy](#accuracy-and-how-far-to-trust-it).
- Both classes are Korean-language mobile screenshots. Light/dark themes, other locales, and tablet layouts are untested.
- The classifier routes between two platforms and nothing else. An "other/unknown" rejection class would make the OCR pipeline more robust against anything that is neither app.

## Provenance

Five Colab notebooks written over a week. Three of them were still called `UntitledNN.ipynb` when this repository was assembled; the table below maps each one back to the name and date it had in Colab. **Work period: Nov 27 – Dec 3, 2025.**

| File | Original name | Date |
|---|---|---|
| `인스타_카카오 분류모델.ipynb` | (same) | 2025-11-27 |
| `classifier_5fold_improved.ipynb` | `Untitled20.ipynb` | 2025-11-28 |
| `parse_which_keras_h5.ipynb` | `Untitled21.ipynb` | 2025-11-30 |
| `parse_which.ipynb` | (same) | 2025-12-02 |
| `classifier_eval_confidence.ipynb` | `Untitled25.ipynb` | 2025-12-03 |

## License

MIT ([LICENSE](LICENSE)).
