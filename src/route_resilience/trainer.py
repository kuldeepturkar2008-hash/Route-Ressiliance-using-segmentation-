"""Phase III: Locked-BN discriminative fine-tuning, WiSE-FT ensembling, and 8-Fold D4 TTA calibration."""

import copy
import gc
import os
import time
from contextlib import nullcontext
from typing import Optional

import torch

from .config import PipelineConfig
from .data import build_dataloaders
from .evaluation import evaluate_epoch, find_optimal_threshold
from .losses import CompositeRoadLoss
from .model import RoadExtractionModelV3, smart_load_checkpoint


def train_and_optimize_iou(
    cfg: PipelineConfig,
    data_dir: str,
    weights_path: Optional[str],
    output_dir: str,
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 4,
):
    is_cuda = torch.cuda.is_available() and device.type == "cuda"
    use_amp = is_cuda and cfg.AMP_ENABLED

    model = RoadExtractionModelV3(in_channels=cfg.IN_CHANNELS)
    model, _ = smart_load_checkpoint(model, weights_path, device=device)

    base_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_loader, val_loader, _ = build_dataloaders(
        data_dir, cfg=cfg, batch_size=batch_size, val_split=cfg.VAL_SPLIT, seed=cfg.SEED
    )

    os.makedirs(output_dir, exist_ok=True)
    best_path = os.path.join(output_dir, "best_model.pth")
    init_metrics = evaluate_epoch(
        model, val_loader, device, use_tta=False, threshold=0.50, buffer_px=cfg.RELAXED_IOU_BUFFER_PX
    )
    best_val_iou = init_metrics["val_iou"]
    print(
        f"Starting Checkpoint Single-Pass Val IoU: {best_val_iou:.4f} | "
        f"Relaxed IoU: {init_metrics['val_relaxed_iou']:.4f} | Dice: {init_metrics['val_dice']:.4f}"
    )

    torch.save({"model_state_dict": base_state_dict, "best_val_iou": best_val_iou, "epoch": 0}, best_path)

    encoder_params, decoder_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "encoder" in name or "backbone" in name:
            encoder_params.append(param)
        else:
            decoder_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": cfg.BACKBONE_LR, "weight_decay": cfg.WEIGHT_DECAY},
            {"params": decoder_params, "lr": cfg.BASE_LR, "weight_decay": cfg.WEIGHT_DECAY},
        ],
        eps=cfg.ADAM_EPS,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = CompositeRoadLoss(cfg)

    grad_accum = max(1, cfg.GRAD_ACCUM_STEPS)
    print(
        f"Starting Direct-IoU Fine-Tuning for {epochs} epochs on {device} "
        f"(Locked BN stats, Eff. Batch Size: {batch_size * grad_accum})..."
    )

    best_tuned_state = copy.deepcopy(base_state_dict)

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        model.lock_bn_stats()
        running_loss = 0.0
        n_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        freeze_enc = epoch == 0
        for p in encoder_params:
            p.requires_grad = not freeze_enc

        for step, batch in enumerate(train_loader):
            images = batch[0].to(device, non_blocking=True)
            road_targets = batch[1].to(device, non_blocking=True)
            occ_targets = batch[2].to(device, non_blocking=True)
            orient_targets = batch[3].to(device, non_blocking=True)
            pixel_weights = batch[4].to(device, non_blocking=True)

            ctx = torch.amp.autocast("cuda", enabled=use_amp) if use_amp else nullcontext()
            with ctx:
                road_logits, occ_logits, orient_logits = model(images)
                loss, loss_dict = criterion(
                    road_logits,
                    occ_logits,
                    orient_logits,
                    road_targets,
                    occ_targets,
                    orient_targets,
                    pixel_weights,
                    epoch=epoch,
                    total_epochs=epochs,
                )
                loss_scaled = loss / grad_accum

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            if use_amp:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            if ((step + 1) % grad_accum == 0) or ((step + 1) == n_batches):
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.MAX_GRAD_NORM)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()
            if (step + 1) % max(1, (n_batches // 5)) == 0 or (step + 1) == n_batches:
                print(
                    f"  Epoch [{epoch+1:02d}/{epochs:02d}] | Step [{step+1:04d}/{n_batches:04d}] | "
                    f"Loss: {loss.item():.4f} (IoU Loss: {loss_dict['l_iou']:.4f}, Dice Loss: {loss_dict['l_dice']:.4f})"
                )

        scheduler.step()
        val_m = evaluate_epoch(
            model, val_loader, device, use_tta=False, threshold=0.50, buffer_px=cfg.RELAXED_IOU_BUFFER_PX
        )
        elapsed = time.time() - t0

        print(
            f"[EPOCH {epoch+1:02d}/{epochs:02d}] Train Loss: {running_loss/max(n_batches,1):.4f} | "
            f"Single-Pass Val IoU: {val_m['val_iou']:.4f} | Relaxed IoU: {val_m['val_relaxed_iou']:.4f} | "
            f"Val Dice: {val_m['val_dice']:.4f} | Occ-Recall: {val_m['val_occlusion_recall']:.4f} | Time: {elapsed:.1f}s"
        )

        if val_m["val_iou"] >= best_val_iou:
            best_val_iou = val_m["val_iou"]
            best_tuned_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {"model_state_dict": best_tuned_state, "best_val_iou": best_val_iou, "epoch": epoch + 1},
                best_path,
            )
            print(f"  New Peak Single-Pass Checkpoint Saved -> {best_path} (Val IoU: {best_val_iou:.4f})")

        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    # WiSE-FT Weight-Space Ensembling
    print("\nRunning WiSE-FT Weight-Space Interpolation Sweep...")
    current_last_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    candidate_ensembles = [
        ("Base Checkpoint (alpha=0.00)", 0.00, base_state_dict),
        ("WiSE-FT Blend (alpha=0.35)", 0.35, current_last_state),
        ("WiSE-FT Blend (alpha=0.65)", 0.65, current_last_state),
        ("Best Tuned Checkpoint (alpha=1.00)", 1.00, best_tuned_state),
    ]

    winning_state = base_state_dict
    winning_iou = -1.0
    winning_name = "Base Checkpoint"

    for label, alpha, target_sd in candidate_ensembles:
        blended_sd = {}
        for k in base_state_dict:
            if base_state_dict[k].is_floating_point():
                blended_sd[k] = (1.0 - alpha) * base_state_dict[k] + alpha * target_sd[k]
            else:
                blended_sd[k] = target_sd[k]
        model.load_state_dict(blended_sd, strict=True)
        m = evaluate_epoch(
            model, val_loader, device, use_tta=False, threshold=0.50, buffer_px=cfg.RELAXED_IOU_BUFFER_PX
        )
        print(f"  - {label:<36} -> Single-Pass Val IoU: {m['val_iou']:.4f} | Relaxed IoU: {m['val_relaxed_iou']:.4f}")
        if m["val_iou"] > winning_iou:
            winning_iou = m["val_iou"]
            winning_state = blended_sd
            winning_name = label

    print(f"Selected Optimal Weight State: {winning_name} (Single-Pass Val IoU: {winning_iou:.4f})")
    model.load_state_dict(winning_state, strict=True)

    print("\nRunning 8-Fold Dihedral (D4) TTA & Fine-Grained Threshold Sweeper...")
    best_thresh, tta_metrics = find_optimal_threshold(
        model,
        val_loader,
        device,
        use_tta=cfg.USE_TTA,
        use_8fold=cfg.USE_8FOLD_TTA,
        buffer_px=cfg.RELAXED_IOU_BUFFER_PX,
    )

    torch.save(
        {
            "model_state_dict": winning_state,
            "best_val_iou": tta_metrics["val_iou"],
            "optimal_threshold": best_thresh,
        },
        best_path,
    )

    print(
        f"\nFINAL CALIBRATED 8-FOLD TTA RESULTS:\n"
        f"  - Strict Val IoU        : {tta_metrics['val_iou']:.4f} ({tta_metrics['val_iou']*100:.2f}%)\n"
        f"  - Relaxed IoU (4px)     : {tta_metrics['val_relaxed_iou']:.4f} ({tta_metrics['val_relaxed_iou']*100:.2f}%)\n"
        f"  - Val Dice Score        : {tta_metrics['val_dice']:.4f} ({tta_metrics['val_dice']*100:.2f}%)\n"
        f"  - Val Precision / Recall: {tta_metrics['val_precision']:.4f} / {tta_metrics['val_recall']:.4f}\n"
        f"  - Occlusion-Recall      : {tta_metrics['val_occlusion_recall']:.4f}\n"
        f"  - Optimal Threshold     : {best_thresh:.2f}"
    )
    return model, best_thresh, tta_metrics
