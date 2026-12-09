"""Configuration, reproducibility seeding, hardware detection, and path discovery."""

import glob
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch


def configure_environment(seed: int = 42) -> None:
    """Set thread-safe environment variables and deterministic seeds."""
    os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cv2.setNumThreads(0)
    seed_everything(seed)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class PipelineConfig:
    IMAGE_SIZE: int = 512
    IN_CHANNELS: int = 3
    NUM_ORIENT_BINS: int = 37

    BATCH_SIZE: int = 4
    GRAD_ACCUM_STEPS: int = 4       # Effective batch size = 16
    EPOCHS: int = 4                 # 4-epoch precision polish on ground-truth data
    BASE_LR: float = 2.5e-5         # Gentle decoder LR to sharpen road boundaries
    BACKBONE_LR: float = 3.0e-6     # Ultra-low encoder LR to preserve pretrained features
    WEIGHT_DECAY: float = 1e-4
    ADAM_EPS: float = 1e-4
    AMP_ENABLED: bool = True
    MAX_GRAD_NORM: float = 1.0
    USE_TTA: bool = True
    USE_8FOLD_TTA: bool = True      # Full D4 Dihedral 8-Fold TTA

    VAL_SPLIT: float = 0.10
    SEED: int = 42
    NUM_WORKERS: int = 0
    TRAIN_OCC_PROB: float = 0.50    # 50% clean + 50% occluded during fine-tuning

    # Direct IoU-maximizing composite loss weights
    W_IOU: float = 1.20
    W_DICE: float = 1.00
    W_FOCAL: float = 0.50
    W_CLDICE_INIT: float = 0.05
    W_CLDICE_FINAL: float = 0.10
    W_BOUNDARY: float = 0.15
    W_OCC: float = 0.10
    W_ORIENT: float = 0.05

    # Tuned DSU-MST graph healing & stress-testing bounds
    MIN_COMPONENT_AREA: int = 35
    MAX_GAP_PX: float = 55.0
    MAX_BEARING_ANGLE_DEG: float = 55.0
    METERS_PER_PIXEL: float = 5.0
    VEHICLE_SPEED_MS: float = 8.333
    BETWEENNESS_K: int = 300
    FLOOD_RADIUS_PX: float = 45.0
    RELAXED_IOU_BUFFER_PX: int = 4


class PathFinder:
    """Discovers dataset, checkpoint, and output paths locally or on Kaggle."""

    @staticmethod
    def discover() -> Dict[str, Optional[str]]:
        paths: Dict[str, Optional[str]] = {
            "weights": None,
            "train_dir": None,
            "sample_dir": None,
            "output_dir": "/kaggle/working/output" if os.path.exists("/kaggle") else "./outputs",
        }
        os.makedirs(paths["output_dir"], exist_ok=True)

        weight_candidates = [
            "/kaggle/input/0.70_iou_1/0.70iou_1*",
            "/kaggle/input/0-70-iou-1/0.70iou_1*",
            "/kaggle/input/*/0.70iou_1*",
            "/kaggle/input/datasets/*/0.70_iou_1/0.70iou_1*",
            "/kaggle/input/datasets/*/0-70-iou-1/0.70iou_1*",
            "/kaggle/input/datasets/rajitdhakad/road-extraction-weights/best_model.pth",
            "/kaggle/input/road-extraction-weights/best_model.pth",
            "/kaggle/working/output/best_model.pth",
            "./weights/best_model.pth",
            "./best_model.pth",
        ]
        for pattern in weight_candidates:
            matches = sorted(glob.glob(pattern))
            if matches:
                paths["weights"] = matches[0]
                break

        if not paths["weights"] and os.path.exists("/kaggle/input"):
            exact_files = sorted(glob.glob("/kaggle/input/**/0.70iou_1*", recursive=True))
            if exact_files:
                paths["weights"] = exact_files[0]
            else:
                all_pths = sorted(glob.glob("/kaggle/input/**/*.pth", recursive=True))
                if all_pths:
                    preferred = [p for p in all_pths if "70" in p]
                    paths["weights"] = preferred[0] if preferred else all_pths[0]

        train_candidates = [
            "/kaggle/input/datasets/balraj98/deepglobe-road-extraction-dataset/train",
            "/kaggle/input/deepglobe-road-extraction-dataset/train",
            "./data/train",
        ]
        for tc in train_candidates:
            if os.path.isdir(tc):
                paths["train_dir"] = tc
                break
        if not paths["train_dir"] and os.path.exists("/kaggle/input"):
            mask_matches = glob.glob("/kaggle/input/**/*_mask.png", recursive=True)
            if mask_matches:
                paths["train_dir"] = str(Path(mask_matches[0]).parent)

        sample_candidates = [
            "/kaggle/input/datasets/rajitdhakad/sample-data-bah",
            "/kaggle/input/sample-data-bah",
            "/kaggle/input/sample-data-bah/my_images",
            "/kaggle/input/datasets/balraj98/deepglobe-road-extraction-dataset/valid",
            "/kaggle/input/deepglobe-road-extraction-dataset/valid",
            "./data/sample_images",
            "./sample_images",
        ]
        for sc in sample_candidates:
            if os.path.isdir(sc) and glob.glob(os.path.join(sc, "**/*.jpg"), recursive=True):
                paths["sample_dir"] = sc
                break

        if not paths["sample_dir"]:
            paths["sample_dir"] = paths["train_dir"]

        return paths
