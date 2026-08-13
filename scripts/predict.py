"""CLI for single-image inference from notebooks/parse_which.ipynb (cell 6).

Usage:
    python scripts/predict.py path/to/screenshot.png --model final_agent_model_pytorch.pth
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from kakao_insta_detector.infer import predict_image


def main():
    parser = argparse.ArgumentParser(description="Classify a screenshot as KakaoTalk or Instagram DM")
    parser.add_argument('image', help="Path to the screenshot image")
    parser.add_argument('--model', default='final_agent_model_pytorch.pth',
                        help="Path to the trained state dict (.pth)")
    args = parser.parse_args()

    predict_image(args.image, args.model)


if __name__ == '__main__':
    main()
