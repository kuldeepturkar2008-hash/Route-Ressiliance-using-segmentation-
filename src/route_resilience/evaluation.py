"""Phase III-B: 8-Fold Dihedral (D4) TTA, segmentation metrics, and threshold calibration."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def predict_with_tta(
    model: nn.Module,
    imgs: torch.Tensor,
    use_tta: bool = True,
    use_8fold: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run single-pass, 4-fold flip TTA, or full 8-fold dihedral (D4) TTA."""
    r_log, o_log, _ = model(imgs)
    if not use_tta:
        return torch.sigmoid(r_log), torch.sigmoid(o_log)

    # 1. Identity
    r_prob = torch.sigmoid(r_log)
    o_prob = torch.sigmoid(o_log)

    # 2. Horizontal Flip
    r_h, o_h, _ = model(torch.flip(imgs, dims=[3]))
    r_prob += torch.flip(torch.sigmoid(r_h), dims=[3])
    o_prob += torch.flip(torch.sigmoid(o_h), dims=[3])

    # 3. Vertical Flip
    r_v, o_v, _ = model(torch.flip(imgs, dims=[2]))
    r_prob += torch.flip(torch.sigmoid(r_v), dims=[2])
    o_prob += torch.flip(torch.sigmoid(o_v), dims=[2])

    # 4. 180-Degree Rotation (HV Flip)
    r_hv, o_hv, _ = model(torch.flip(imgs, dims=[2, 3]))
    r_prob += torch.flip(torch.sigmoid(r_hv), dims=[2, 3])
    o_prob += torch.flip(torch.sigmoid(o_hv), dims=[2, 3])

    if not use_8fold:
        return r_prob / 4.0, o_prob / 4.0

    # 5. 90-Degree Rotation
    r_90, o_90, _ = model(torch.rot90(imgs, k=1, dims=[2, 3]))
    r_prob += torch.rot90(torch.sigmoid(r_90), k=-1, dims=[2, 3])
    o_prob += torch.rot90(torch.sigmoid(o_90), k=-1, dims=[2, 3])

    # 6. 270-Degree Rotation
    r_270, o_270, _ = model(torch.rot90(imgs, k=3, dims=[2, 3]))
    r_prob += torch.rot90(torch.sigmoid(r_270), k=-3, dims=[2, 3])
    o_prob += torch.rot90(torch.sigmoid(o_270), k=-3, dims=[2, 3])

    # 7. Main Diagonal Transpose
    r_tr, o_tr, _ = model(imgs.transpose(2, 3))
    r_prob += torch.sigmoid(r_tr).transpose(2, 3)
    o_prob += torch.sigmoid(o_tr).transpose(2, 3)

    # 8. Anti-Diagonal Transpose
    imgs_atr = torch.flip(imgs, dims=[2, 3]).transpose(2, 3)
    r_atr, o_atr, _ = model(imgs_atr)
    r_prob += torch.flip(torch.sigmoid(r_atr).transpose(2, 3), dims=[2, 3])
    o_prob += torch.flip(torch.sigmoid(o_atr).transpose(2, 3), dims=[2, 3])

    return r_prob / 8.0, o_prob / 8.0


def compute_comprehensive_metrics(
    road_probs: torch.Tensor,
    road_targets: torch.Tensor,
    occ_targets: Optional[torch.Tensor] = None,
    threshold: float = 0.50,
    buffer_px: int = 4,
) -> Dict[str, float]:
    with torch.no_grad():
        preds = (road_probs > threshold).float()
        targets_f = road_targets.float()

        tp = (preds * targets_f).sum().item()
        fp = (preds * (1.0 - targets_f)).sum().item()
        fn = ((1.0 - preds) * targets_f).sum().item()

        iou = tp / max(tp + fp + fn, 1e-7) if (tp + fp + fn) > 0 else 1.0
        dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-7) if (tp + fp + fn) > 0 else 1.0
        precision = tp / max(tp + fp, 1e-7) if (tp + fp) > 0 else 1.0
        recall = tp / max(tp + fn, 1e-7) if (tp + fn) > 0 else 1.0

        k_size = 2 * buffer_px + 1
        targets_dilated = F.max_pool2d(targets_f, kernel_size=k_size, stride=1, padding=buffer_px)
        preds_dilated = F.max_pool2d(preds, kernel_size=k_size, stride=1, padding=buffer_px)

        relaxed_tp_prec = (preds * targets_dilated).sum().item()
        relaxed_tp_rec = (targets_f * preds_dilated).sum().item()
        r_prec = relaxed_tp_prec / max(preds.sum().item(), 1e-7)
        r_rec = relaxed_tp_rec / max(targets_f.sum().item(), 1e-7)
        relaxed_iou = (r_prec * r_rec) / max(r_prec + r_rec - r_prec * r_rec, 1e-7)

        occ_recall = recall
        if occ_targets is not None:
            occ_road_mask = (targets_f > 0.5) & (occ_targets.float() > 0.5)
            occ_road_total = occ_road_mask.float().sum().item()
            if occ_road_total > 0:
                occ_tp = (preds * occ_road_mask.float()).sum().item()
                occ_recall = occ_tp / occ_road_total

        return {
            "iou": float(iou),
            "relaxed_iou": float(relaxed_iou),
            "dice": float(dice),
            "precision": float(precision),
            "recall": float(recall),
            "occlusion_recall": float(occ_recall),
        }


def evaluate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
    use_8fold: bool = True,
    threshold: float = 0.50,
    buffer_px: int = 4,
) -> Dict[str, float]:
    model.eval()
    totals = {
        "iou": 0.0,
        "relaxed_iou": 0.0,
        "dice": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "occlusion_recall": 0.0,
    }
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch[0].to(device, non_blocking=True)
            r_tgt = batch[1].to(device, non_blocking=True)
            o_tgt = batch[2].to(device, non_blocking=True)
            r_probs, _ = predict_with_tta(model, imgs, use_tta=use_tta, use_8fold=use_8fold)
            m = compute_comprehensive_metrics(
                r_probs, r_tgt, o_tgt, threshold=threshold, buffer_px=buffer_px
            )
            for k in totals:
                totals[k] += m[k]
            count += 1
    return {f"val_{k}": totals[k] / max(count, 1) for k in totals}


def find_optimal_threshold(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_tta: bool = True,
    use_8fold: bool = True,
    buffer_px: int = 4,
) -> Tuple[float, Dict[str, float]]:
    """Fine-grained 11-point threshold sweep across TTA probabilities."""
    model.eval()
    candidates = [0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62]
    agg = {
        t: {
            "iou": 0.0,
            "relaxed_iou": 0.0,
            "dice": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "occlusion_recall": 0.0,
        }
        for t in candidates
    }
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            imgs = batch[0].to(device, non_blocking=True)
            r_tgt = batch[1].to(device, non_blocking=True)
            o_tgt = batch[2].to(device, non_blocking=True)
            r_probs, _ = predict_with_tta(model, imgs, use_tta=use_tta, use_8fold=use_8fold)
            for t in candidates:
                m = compute_comprehensive_metrics(
                    r_probs, r_tgt, o_tgt, threshold=t, buffer_px=buffer_px
                )
                for k in agg[t]:
                    agg[t][k] += m[k]
            count += 1

    best_t = 0.50
    best_iou = -1.0
    for t in candidates:
        for k in agg[t]:
            agg[t][k] /= max(count, 1)
        if agg[t]["iou"] > best_iou:
            best_iou = agg[t]["iou"]
            best_t = t

    best_metrics = {f"val_{k}": agg[best_t][k] for k in agg[best_t]}
    print(
        f"Optimal 8-Fold TTA Threshold Calibrated to: {best_t:.2f} | "
        f"Peak Val IoU: {best_metrics['val_iou']:.4f} | "
        f"Relaxed IoU: {best_metrics['val_relaxed_iou']:.4f} | "
        f"Val Dice: {best_metrics['val_dice']:.4f}"
    )
    return best_t, best_metrics
