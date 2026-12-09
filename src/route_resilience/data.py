"""Phase I: Dataset ingestion, Indian atmospheric occlusion synthesis, and orientation targets."""

import glob
import os
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import PipelineConfig


def compute_road_orientations(mask_hw_uint8: np.ndarray, num_bins: int = 36) -> np.ndarray:
    """Compute 36-bin road tangent orientation targets via Sobel gradients."""
    road_mask = (mask_hw_uint8 > 127).astype(np.uint8)
    orient_hw = np.zeros(mask_hw_uint8.shape, dtype=np.int64)
    if not np.any(road_mask):
        return orient_hw

    blurred = cv2.GaussianBlur(road_mask.astype(np.float32), (5, 5), sigmaX=1.0)
    sobel_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    angle = np.mod(np.arctan2(-sobel_y, sobel_x), np.pi)
    bin_idx = np.floor(angle / (np.pi / float(num_bins))).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, num_bins - 1) + 1
    orient_hw[road_mask > 0] = bin_idx[road_mask > 0]
    return orient_hw


def apply_indian_occlusions(rgb_uint8_hwc: np.ndarray, mask_hw_uint8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize elliptical tree-canopy shadows (3-6) and translucent clouds over road tiles."""
    h, w, _ = rgb_uint8_hwc.shape
    aug_rgb = rgb_uint8_hwc.copy().astype(np.float32)
    occ_mask = np.zeros((h, w), dtype=np.uint8)
    road_coords = np.argwhere(mask_hw_uint8 > 127)

    num_shadows = random.randint(3, 6)
    for _ in range(num_shadows):
        if len(road_coords) > 0:
            cy, cx = road_coords[random.randint(0, len(road_coords) - 1)]
            cx = int(np.clip(cx + random.randint(-12, 12), 0, w - 1))
            cy = int(np.clip(cy + random.randint(-12, 12), 0, h - 1))
        else:
            cx, cy = random.randint(0, w - 1), random.randint(0, h - 1)

        axes = (random.randint(18, 55), random.randint(10, 30))
        angle = random.randint(0, 180)
        ellipse_pattern = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(ellipse_pattern, (cx, cy), axes, angle, 0, 360, 1.0, -1)
        blurred_ellipse = cv2.GaussianBlur(ellipse_pattern, (21, 21), sigmaX=7.0)
        shadow_darkening = random.uniform(0.45, 0.75)
        for c in range(3):
            aug_rgb[:, :, c] = aug_rgb[:, :, c] * (1.0 - blurred_ellipse * shadow_darkening)
        occ_mask[blurred_ellipse > 0.35] = 255

    if random.random() < 0.30:
        cx, cy = random.randint(0, w - 1), random.randint(0, h - 1)
        axes = (random.randint(40, 110), random.randint(30, 80))
        angle = random.randint(0, 180)
        cloud_pattern = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(cloud_pattern, (cx, cy), axes, angle, 0, 360, 1.0, -1)
        cloud_blurred = cv2.GaussianBlur(cloud_pattern, (35, 35), sigmaX=12.0)
        for c in range(3):
            aug_rgb[:, :, c] = aug_rgb[:, :, c] * (1.0 - cloud_blurred * 0.45) + 235.0 * (cloud_blurred * 0.45)
        occ_mask[cloud_blurred > 0.30] = 255

    return np.clip(aug_rgb, 0.0, 255.0).astype(np.uint8), occ_mask


class DeepGlobeJPGDataset(Dataset):
    """DeepGlobe 512x512 RGB dataset with 50/50 occlusion mixing and symmetric Canny edge weights."""

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        img_size: int = 512,
        is_training: bool = True,
        train_occ_prob: float = 0.50,
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.img_size = img_size
        self.is_training = is_training
        self.train_occ_prob = train_occ_prob
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        if self.mask_paths and idx < len(self.mask_paths) and self.mask_paths[idx]:
            m = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
            if m is not None:
                mask = m

        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[0] != self.img_size or mask.shape[1] != self.img_size:
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        occ_mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        if self.is_training:
            if random.random() < self.train_occ_prob:
                img, occ_mask = apply_indian_occlusions(img, mask)
            if random.random() < 0.5:
                img, mask, occ_mask = np.fliplr(img).copy(), np.fliplr(mask).copy(), np.fliplr(occ_mask).copy()
            if random.random() < 0.5:
                img, mask, occ_mask = np.flipud(img).copy(), np.flipud(mask).copy(), np.flipud(occ_mask).copy()
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                img, mask, occ_mask = (
                    np.rot90(img, k).copy(),
                    np.rot90(mask, k).copy(),
                    np.rot90(occ_mask, k).copy(),
                )
        else:
            rng_state = random.getstate()
            random.seed(idx + 1000)
            img, occ_mask = apply_indian_occlusions(img, mask)
            random.setstate(rng_state)

        rgb_norm = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        img_tensor = torch.from_numpy(rgb_norm.transpose(2, 0, 1).copy()).float()

        road_bin = mask > 127
        road_mask_tensor = torch.from_numpy(road_bin.astype(np.float32)).unsqueeze(0)
        occ_mask_tensor = torch.from_numpy((occ_mask > 127).astype(np.float32)).unsqueeze(0)

        # Symmetric boundary weighting to penalize inner FNs and outer FPs equally
        edges = cv2.Canny(mask, 50, 150) > 0
        dilated_edge = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
        sym_boundary_weight = 1.0 + dilated_edge.astype(np.float32) * 1.5
        occ_road_boost = (road_bin & (occ_mask > 127)).astype(np.float32) * 1.0
        pixel_weight_tensor = torch.from_numpy(sym_boundary_weight + occ_road_boost).unsqueeze(0).float()

        orient_arr = compute_road_orientations(mask, num_bins=36)
        orient_tensor = torch.from_numpy(orient_arr).long()

        return img_tensor, road_mask_tensor, occ_mask_tensor, orient_tensor, pixel_weight_tensor


def build_dataloaders(
    data_dir: str,
    cfg: PipelineConfig,
    batch_size: int = 4,
    val_split: float = 0.10,
    seed: int = 42,
):
    sat_files = sorted(glob.glob(os.path.join(data_dir, "**/*_sat.jpg"), recursive=True))
    if not sat_files:
        sat_files = sorted([
            p for p in glob.glob(os.path.join(data_dir, "**/*.jpg"), recursive=True)
            if not p.endswith("_mask.jpg")
        ])

    image_paths, mask_paths = [], []
    for p in sat_files:
        stem = Path(p).stem.replace("_sat", "")
        parent = str(Path(p).parent)
        candidates = [
            p.replace("_sat.jpg", "_mask.png"),
            p.replace(".jpg", "_mask.png"),
            p.replace("_sat.jpg", "_mask.jpg"),
            os.path.join(parent, f"{stem}_mask.png"),
            os.path.join(parent, "masks", f"{stem}.png"),
            os.path.join(parent, "masks", f"{stem}_mask.png"),
        ]
        found_mask = next((c for c in candidates if os.path.exists(c) and c != p), None)
        if found_mask:
            image_paths.append(p)
            mask_paths.append(found_mask)

    if not image_paths:
        raise FileNotFoundError(f"No paired satellite/mask images found in {data_dir}")

    rng = random.Random(seed)
    indices = list(range(len(image_paths)))
    rng.shuffle(indices)

    num_val = max(1, int(len(image_paths) * val_split))
    val_idx, train_idx = indices[:num_val], indices[num_val:]

    train_ds = DeepGlobeJPGDataset(
        [image_paths[i] for i in train_idx],
        [mask_paths[i] for i in train_idx],
        img_size=cfg.IMAGE_SIZE,
        is_training=True,
        train_occ_prob=cfg.TRAIN_OCC_PROB,
    )
    val_ds = DeepGlobeJPGDataset(
        [image_paths[i] for i in val_idx],
        [mask_paths[i] for i in val_idx],
        img_size=cfg.IMAGE_SIZE,
        is_training=False,
        train_occ_prob=cfg.TRAIN_OCC_PROB,
    )

    actual_bs = min(batch_size, len(train_ds))
    train_loader = DataLoader(
        train_ds,
        batch_size=actual_bs,
        shuffle=True,
        drop_last=(len(train_ds) > actual_bs),
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, len(val_ds)),
        shuffle=False,
        drop_last=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )
    print(f"Dataset Ready: {len(train_ds)} Train | {len(val_ds)} Val images (Batch Size: {actual_bs})")
    return train_loader, val_loader, [image_paths[i] for i in val_idx]
