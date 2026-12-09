"""Phase III-A: Direct Soft-IoU (Jaccard) + multi-task composite road loss."""

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PipelineConfig


def soft_iou_loss(pred_logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Directly optimizes the Intersection-over-Union (Jaccard) metric."""
    preds = torch.sigmoid(pred_logits.float())
    targets_f = targets.float()
    inter = (preds * targets_f).sum(dim=(2, 3))
    union = preds.sum(dim=(2, 3)) + targets_f.sum(dim=(2, 3)) - inter
    return 1.0 - ((inter + smooth) / (union + smooth)).mean()


def soft_dice_loss(pred_logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    preds = torch.sigmoid(pred_logits.float())
    targets_f = targets.float()
    inter = (preds * targets_f).sum(dim=(2, 3))
    union = preds.sum(dim=(2, 3)) + targets_f.sum(dim=(2, 3))
    return 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()


def soft_skeletonize(x: torch.Tensor, iters: int = 3) -> torch.Tensor:
    skel = torch.zeros_like(x)
    curr = x
    for _ in range(iters):
        eroded = -F.max_pool2d(-curr, 3, 1, 1)
        opened = F.max_pool2d(eroded, 3, 1, 1)
        skel = torch.max(skel, F.relu(curr - opened))
        curr = eroded
    return torch.clamp(skel, 0.0, 1.0)


def soft_cldice_loss(pred_logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-4) -> torch.Tensor:
    preds = torch.sigmoid(pred_logits.float())
    targets_f = targets.float()
    skel_pred = soft_skeletonize(preds, iters=3)
    skel_target = soft_skeletonize(targets_f, iters=3)
    tprec = ((skel_pred * targets_f).sum(dim=(2, 3)) + smooth) / (skel_pred.sum(dim=(2, 3)) + smooth)
    tsens = ((skel_target * preds).sum(dim=(2, 3)) + smooth) / (skel_target.sum(dim=(2, 3)) + smooth)
    return 1.0 - ((2.0 * tprec * tsens) / (tprec + tsens + smooth)).mean()


def balanced_focal_bce_loss(
    pred_logits: torch.Tensor,
    targets: torch.Tensor,
    pixel_weights: torch.Tensor,
    alpha: float = 0.50,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Alpha=0.50 balances False Positives and False Negatives equally for strict IoU."""
    logits_f = pred_logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    p = torch.sigmoid(logits_f)
    p_t = p * targets_f + (1.0 - p) * (1.0 - targets_f)
    alpha_t = alpha * targets_f + (1.0 - alpha) * (1.0 - targets_f)
    focal = alpha_t * ((1.0 - p_t).clamp(1e-6, 1.0) ** gamma) * bce
    return (focal * pixel_weights.float()).mean()


def boundary_loss(pred_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    laplacian = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=torch.float32,
        device=pred_logits.device,
    ).view(1, 1, 3, 3)
    b_pred = F.conv2d(torch.sigmoid(pred_logits.float()), laplacian, padding=1).abs()
    b_target = F.conv2d(targets.float(), laplacian, padding=1).abs()
    return F.l1_loss(b_pred, b_target)


class CompositeRoadLoss(nn.Module):
    def __init__(self, cfg: PipelineConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, r_log, o_log, orient_log, r_tgt, o_tgt, orient_tgt, pixel_weights, epoch, total_epochs):
        ctx = torch.amp.autocast("cuda", enabled=False) if torch.cuda.is_available() else nullcontext()
        with ctx:
            r_log_f = r_log.float()
            o_log_f = o_log.float()
            orient_log_f = orient_log.float()

            ramp = min(1.0, float(epoch) / max(float(total_epochs), 1.0))
            w_cldice = self.cfg.W_CLDICE_INIT + ramp * (self.cfg.W_CLDICE_FINAL - self.cfg.W_CLDICE_INIT)

            l_iou = soft_iou_loss(r_log_f, r_tgt)
            l_dice = soft_dice_loss(r_log_f, r_tgt)
            l_focal = balanced_focal_bce_loss(r_log_f, r_tgt, pixel_weights, alpha=0.50)
            l_cldice = soft_cldice_loss(r_log_f, r_tgt)
            l_bound = boundary_loss(r_log_f, r_tgt)
            l_occ = F.binary_cross_entropy_with_logits(o_log_f, o_tgt.float())

            orient_tgt_4d = orient_tgt.unsqueeze(1).float() if orient_tgt.dim() == 3 else orient_tgt.float()
            orient_down = F.interpolate(orient_tgt_4d, size=orient_log_f.shape[2:], mode="nearest").long().squeeze(1)
            if (orient_down > 0).any():
                l_orient = F.cross_entropy(orient_log_f, orient_down, ignore_index=0)
            else:
                l_orient = torch.tensor(0.0, device=r_log.device)

            total = (
                self.cfg.W_IOU * l_iou
                + self.cfg.W_DICE * l_dice
                + self.cfg.W_FOCAL * l_focal
                + w_cldice * l_cldice
                + self.cfg.W_BOUNDARY * l_bound
                + self.cfg.W_OCC * l_occ
                + self.cfg.W_ORIENT * l_orient
            )
            return total, {
                "loss_total": float(total.item()),
                "l_iou": float(l_iou.item()),
                "l_dice": float(l_dice.item()),
            }
