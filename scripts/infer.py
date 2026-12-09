#!/usr/bin/env python3
"""CLI entry point for headless road extraction, DSU-MST healing, flood rerouting & GraphML export."""

import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from route_resilience.config import PathFinder, PipelineConfig, configure_environment, get_device
from route_resilience.model import RoadExtractionModelV3, smart_load_checkpoint
from route_resilience.pipeline import run_image_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run Route Resilience inference & graph analysis on satellite tiles.")
    parser.add_argument("--input", type=str, required=True, help="Path to a single .jpg/.png image or a directory of tiles.")
    parser.add_argument("--weights", type=str, default=None, help="Path to trained checkpoint (.pth).")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Directory for exported masks, .graphml, JSON & dashboards.")
    parser.add_argument("--threshold", type=float, default=0.50, help="Road probability binarization threshold.")
    parser.add_argument("--no-tta", action="store_true", help="Disable 8-Fold D4 TTA for faster inference.")
    parser.add_argument("--max-images", type=int, default=20, help="Maximum images to process when --input is a directory.")
    return parser.parse_args()


def main():
    args = parse_args()
    configure_environment(42)
    device = get_device()
    cfg = PipelineConfig(USE_TTA=not args.no_tta)
    discovered = PathFinder.discover()

    weights_path = args.weights or discovered["weights"]
    model = RoadExtractionModelV3(in_channels=cfg.IN_CHANNELS)
    model, ckpt = smart_load_checkpoint(model, weights_path, device=device)

    threshold = args.threshold
    if ckpt and isinstance(ckpt, dict) and "optimal_threshold" in ckpt and args.threshold == 0.50:
        threshold = float(ckpt["optimal_threshold"])

    input_path = Path(args.input)
    if input_path.is_file():
        images = [str(input_path)]
    elif input_path.is_dir():
        images = sorted([
            p for p in glob.glob(os.path.join(str(input_path), "**/*.*"), recursive=True)
            if p.lower().endswith((".jpg", ".jpeg", ".png")) and not p.endswith("_mask.png") and not p.endswith("_mask.jpg")
        ])[: args.max_images]
    else:
        raise FileNotFoundError(f"Input path does not exist: {args.input}")

    print(f"Running Route Resilience pipeline on {len(images)} image(s) (Threshold={threshold:.2f}, TTA={cfg.USE_TTA})...")
    for img_p in images:
        rep = run_image_pipeline(
            model=model,
            image_path=img_p,
            out_dir=args.output_dir,
            cfg=cfg,
            device=device,
            use_tta=cfg.USE_TTA,
            thresh=threshold,
        )
        if rep:
            print(
                f"  [OK] {rep['stem']} | Bridges: {rep['dsu_bridges']} (+{rep['connectivity_gain_pct']:.1f}% LCC) | "
                f"Resilience R: {rep['resilience_index_R']:.3f} (AUC: {rep['resilience_auc']:.4f}) | "
                f"Flood Detour: {rep['flood_detour_factor']:.2f}x"
            )


if __name__ == "__main__":
    main()
