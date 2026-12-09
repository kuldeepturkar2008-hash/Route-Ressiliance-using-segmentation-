#!/usr/bin/env python3
"""CLI entry point for Direct-IoU fine-tuning, WiSE-FT ensembling, and 8-Fold D4 TTA calibration."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from route_resilience.config import PathFinder, PipelineConfig, configure_environment, get_device
from route_resilience.trainer import train_and_optimize_iou


def parse_args():
    parser = argparse.ArgumentParser(description="Train/fine-tune RoadExtractionModelV3 (ISRO BAH PS-4).")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to DeepGlobe train directory.")
    parser.add_argument("--weights", type=str, default=None, help="Optional pretrained checkpoint path (.pth).")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save checkpoints and logs.")
    parser.add_argument("--epochs", type=int, default=4, help="Number of fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main():
    args = parse_args()
    configure_environment(args.seed)
    device = get_device()
    cfg = PipelineConfig(EPOCHS=args.epochs, BATCH_SIZE=args.batch_size, SEED=args.seed)
    discovered = PathFinder.discover()

    data_dir = args.data_dir or discovered["train_dir"]
    weights_path = args.weights or discovered["weights"]
    output_dir = args.output_dir or discovered["output_dir"]

    if not data_dir:
        raise ValueError("No training data directory found. Pass --data-dir /path/to/deepglobe/train")

    train_and_optimize_iou(
        cfg=cfg,
        data_dir=data_dir,
        weights_path=weights_path,
        output_dir=output_dir,
        device=device,
        epochs=cfg.EPOCHS,
        batch_size=cfg.BATCH_SIZE,
    )


if __name__ == "__main__":
    main()
