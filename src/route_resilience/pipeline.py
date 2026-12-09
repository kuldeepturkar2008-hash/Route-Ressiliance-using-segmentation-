"""Headless deliverable exporter: masks, skeletons, QGIS .graphml, 4-panel dashboard, and JSON reports."""

import json
import os
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
import torch.nn as nn

from .config import PipelineConfig
from .evaluation import predict_with_tta
from .graph_analysis import (
    build_spatial_graph,
    compute_centrality,
    heal_skeleton_dsu_bearing,
    run_resilience_ablation,
    simulate_flood_and_reroute,
)


def clean_road_mask(mask_u8: np.ndarray, min_area: int = 35) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    cleaned = np.zeros_like(mask_u8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255
    return cleaned


def run_image_pipeline(
    model: nn.Module,
    image_path: str,
    out_dir: str,
    cfg: PipelineConfig,
    device: torch.device,
    use_tta: bool = True,
    thresh: float = 0.50,
) -> Optional[dict]:
    os.makedirs(out_dir, exist_ok=True)
    stem = Path(image_path).stem
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None
    img_512 = cv2.resize(img_bgr, (cfg.IMAGE_SIZE, cfg.IMAGE_SIZE))
    img_rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    rgb_n = (img_rgb.astype(np.float32) / 255.0 - mean) / std
    inp = torch.from_numpy(rgb_n.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        r_prob_t, o_prob_t = predict_with_tta(
            model, inp, use_tta=use_tta, use_8fold=cfg.USE_8FOLD_TTA
        )
        road_prob = r_prob_t.squeeze().cpu().numpy()
        occ_prob = o_prob_t.squeeze().cpu().numpy()

    raw_mask = (road_prob > thresh).astype(np.uint8) * 255
    if raw_mask.sum() == 0 and road_prob.max() > 0.20:
        raw_mask = (road_prob > float(np.percentile(road_prob, 93))).astype(np.uint8) * 255

    road_mask = clean_road_mask(raw_mask, min_area=cfg.MIN_COMPONENT_AREA)
    occ_mask_u8 = (occ_prob > 0.50).astype(np.uint8) * 255

    try:
        from skimage.morphology import skeletonize
        skel = skeletonize(road_mask > 0).astype(bool)
    except ImportError:
        skel = road_mask > 0

    healed_skel, bridges, conn_gain_pct = heal_skeleton_dsu_bearing(
        skel, max_gap_px=cfg.MAX_GAP_PX, max_angle_deg=cfg.MAX_BEARING_ANGLE_DEG
    )
    G = build_spatial_graph(healed_skel, bridges, scale_m=cfg.METERS_PER_PIXEL)
    _, heatmap, gatekeepers = compute_centrality(G, k=cfg.BETWEENNESS_K, img_size=cfg.IMAGE_SIZE)
    flood = simulate_flood_and_reroute(
        G,
        flood_radius_px=cfg.FLOOD_RADIUS_PX,
        scale_m=cfg.METERS_PER_PIXEL,
        speed_ms=cfg.VEHICLE_SPEED_MS,
    )
    ablation, auc, res_index_r = run_resilience_ablation(G)

    cv2.imwrite(os.path.join(out_dir, f"{stem}_mask.png"), road_mask)
    cv2.imwrite(os.path.join(out_dir, f"{stem}_occlusion.png"), occ_mask_u8)
    cv2.imwrite(os.path.join(out_dir, f"{stem}_skeleton.png"), healed_skel.astype(np.uint8) * 255)
    nx.write_graphml(G, os.path.join(out_dir, f"{stem}_network.graphml"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 14), facecolor="#0f0f1a")
    for ax in axes.flat:
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="#8888aa")

    axes[0, 0].imshow(img_rgb)
    axes[0, 0].imshow(np.ma.masked_where(road_mask == 0, road_mask), cmap="spring", alpha=0.55)
    for p1, p2 in bridges:
        axes[0, 0].plot([p1[0], p2[0]], [p1[1], p2[1]], color="#00ffff", lw=2.2)
    axes[0, 0].set_title(f"Extracted Roads & {len(bridges)} DSU Bridges (+{conn_gain_pct:.1f}% LCC)", color="white")
    axes[0, 0].axis("off")

    im2 = axes[0, 1].imshow(heatmap, cmap="inferno")
    for gx, gy in gatekeepers:
        axes[0, 1].scatter([gx], [gy], c="#00ffcc", s=70, marker="*", edgecolors="black", zorder=5)
    axes[0, 1].set_title("Betweenness Centrality & Gatekeeper Nodes", color="white")
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)
    axes[0, 1].axis("off")

    axes[1, 0].imshow(img_rgb, alpha=0.45)
    for u, v in list(G.edges())[:4000]:
        ux, uy = G.nodes[u]["x"], G.nodes[u]["y"]
        vx, vy = G.nodes[v]["x"], G.nodes[v]["y"]
        axes[1, 0].plot([ux, vx], [uy, vy], color="#555577", lw=0.7)
    axes[1, 0].add_patch(plt.Circle(flood["flood_center"], flood["flood_radius_px"], color="#ff0055", alpha=0.35))
    if flood["pre_flood_path"]:
        axes[1, 0].plot(
            [p[0] for p in flood["pre_flood_path"]],
            [p[1] for p in flood["pre_flood_path"]],
            color="#00d2ff",
            lw=2.2,
        )
    if flood["post_flood_path"]:
        axes[1, 0].plot(
            [p[0] for p in flood["post_flood_path"]],
            [p[1] for p in flood["post_flood_path"]],
            color="#00ff88",
            lw=2.2,
            ls="--",
        )
    axes[1, 0].set_title(
        f"Flood Reroute (Detour: {flood['detour_factor']:.2f}x | +{flood['travel_time_increase_s']:.1f}s)",
        color="white",
    )
    axes[1, 0].axis("off")

    axes[1, 1].plot([r["pct"] for r in ablation], [r["norm_eff"] for r in ablation], color="#00d2ff", lw=2.2, marker="o")
    axes[1, 1].fill_between([r["pct"] for r in ablation], [r["norm_eff"] for r in ablation], color="#00d2ff", alpha=0.2)
    axes[1, 1].set_title(f"Resilience Index R={res_index_r:.3f} (AUC: {auc:.4f})", color="white")
    axes[1, 1].set_xlabel("% Gatekeeper Nodes Ablated", color="white")
    axes[1, 1].set_ylabel("Normalized Network Efficiency", color="white")

    plt.tight_layout()
    dash_path = os.path.join(out_dir, f"{stem}_dashboard.png")
    plt.savefig(dash_path, dpi=180, facecolor="#0f0f1a")
    plt.close()

    report = {
        "stem": stem,
        "nodes": int(len(G)),
        "edges": int(G.number_of_edges()),
        "dsu_bridges": int(len(bridges)),
        "connectivity_gain_pct": round(conn_gain_pct, 2),
        "resilience_index_R": round(res_index_r, 4),
        "resilience_auc": round(auc, 4),
        "flood_detour_factor": round(flood["detour_factor"], 3),
        "travel_time_increase_s": round(flood["travel_time_increase_s"], 1),
        "gatekeeper_nodes": gatekeepers,
        "dashboard_path": dash_path,
    }
    with open(os.path.join(out_dir, f"{stem}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
