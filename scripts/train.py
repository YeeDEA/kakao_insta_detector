"""CLI for the training pipeline from notebooks/parse_which.ipynb:
5-fold Stratified CV, then full-data retrain and state-dict save.

Usage:
    python scripts/train.py --data-dir ./data --save-path final_agent_model_pytorch.pth
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from kakao_insta_detector.data import build_file_dataframe
from kakao_insta_detector.train import (BATCH_SIZE, EPOCHS, K_FOLDS,
                                        LEARNING_RATE, run_kfold,
                                        train_final_model)


def main():
    parser = argparse.ArgumentParser(description="KakaoTalk vs Instagram DM screenshot classifier — training")
    parser.add_argument('--data-dir', required=True,
                        help="Root folder containing kakao/ and insta/ image subfolders")
    parser.add_argument('--save-path', default='final_agent_model_pytorch.pth',
                        help="Where to save the final state dict")
    parser.add_argument('--k-folds', type=int, default=K_FOLDS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--final-epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--skip-kfold', action='store_true',
                        help="Skip cross-validation and only train the final model")
    args = parser.parse_args()

    full_df = build_file_dataframe(args.data_dir)
    print(f"총 증거물 수: {len(full_df)}개")

    if not args.skip_kfold:
        run_kfold(full_df, k_folds=args.k_folds, epochs=args.epochs,
                  batch_size=args.batch_size, learning_rate=args.lr)

    train_final_model(full_df, save_path=args.save_path,
                      final_epochs=args.final_epochs,
                      batch_size=args.batch_size, learning_rate=args.lr)


if __name__ == '__main__':
    main()
