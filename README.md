# Route Resilience: Occlusion-Robust Road Extraction & Graph-Theoretic Criticality Analysis

**Bharatiya Antariksh Hackathon (BAH) — ISRO Problem Statement 4 (PS-4)**  
**Team:** COSMIC PIRATES | **Institute:** Indian Institute of Technology Kanpur (IIT Kanpur)

An end-to-end perception-to-topology pipeline that extracts urban road networks from occluded satellite imagery, heals canopy/cloud breaks using bearing-constrained Kruskal DSU-MST, identifies critical gatekeeper intersections via betweenness centrality, and stress-tests urban mobility under simulated flood inundation and targeted node ablation.

---

## Key Results (DeepGlobe 512x512 RGB, 622 Held-Out Validation Tiles)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Strict Val IoU (8-Fold D4 TTA)** | **70.93% (0.7093)** | Optimal threshold `0.50` |
| **Relaxed Val IoU (4 px buffer)** | **92.42% (0.9242)** | Standard road-extraction tolerance |
| **Val Dice Score (F1)** | **82.86% (0.8286)** | Multi-task Direct-IoU fine-tuned |
| **Val Precision / Recall** | **81.09% / 84.93%** | Balanced via symmetric Canny edge weights |
| **Occlusion-Recall** | **87.85% (0.8785)** | Evaluated under synthetic tree/cloud occlusions |
| **DSU-MST Connectivity Gain** | **Up to +69.6% LCC** | Verified across 13 sample tiles (`7502_sat`) |
| **Flood Detour Factor** | **1.01x – 1.59x** | 45 px (225 m) inundation rerouting |

---

## 5-Phase System Architecture

1. **Phase I — Data Ingestion & Indian Atmospheric Occlusion Synthesis (`src/route_resilience/data.py`)**
   - Ingests `512x512` DeepGlobe RGB tiles (`5,604` train / `622` val).
   - 50/50 occlusion mixing (`TRAIN_OCC_PROB = 0.50`) with 3–6 elliptical Gaussian-blurred tree shadows (45%–75% darkening) and translucent cloud overlays.
   - Symmetric 5x5 dilated Canny boundary weights (`1.0 + 1.5 * edge + 1.0 * occ_road`) to penalize inner false negatives and outer false positives equally.
   - 36-bin Sobel tangent orientation targets for directional supervision.

2. **Phase II — Hybrid Perception Model (`src/route_resilience/model.py`)**
   - **`RoadExtractionModelV3`** (420/420 layer checkpoint matching):
     - **Encoder:** Custom `MiTB2Backbone` (4 overlapped patch-embedding stages, `[3, 4, 6, 3]` transformer blocks, spatial reduction ratios `R = [8, 4, 2, 1]`).
     - **Decoder:** `DoubleDSCBlock` (Depthwise-Separable Convolutions) + `CBAM` (Channel & Spatial Attention) at every skip-connected stage.
     - **Detached Occlusion Gate:** `road_head` receives `dec_feats * (1.0 + 0.5 * sigmoid(occl_logits.detach()))`, boosting road activations under shadows without corrupting backbone gradients.

3. **Phase III — Direct-IoU Fine-Tuning, WiSE-FT & 8-Fold D4 TTA (`losses.py`, `trainer.py`, `evaluation.py`)**
   - **CompositeRoadLoss (FP32):** Direct Soft-IoU (`1.20`), Soft-Dice (`1.00`), Balanced Focal BCE (`0.50`, `alpha=0.50`), gentle Soft-clDice (`0.05 -> 0.10`), Laplacian Boundary (`0.15`), Occlusion BCE (`0.10`), and Masked Orientation CE (`0.05`).
   - **Locked-BN Fine-Tuning:** Freezes `BatchNorm2d` running stats (`model.lock_bn_stats()`) during small-batch (`4 x 4` grad accum = effective batch 16) fine-tuning with discriminative LRs (`2.5e-5` decoder / `3.0e-6` encoder).
   - **WiSE-FT Weight-Space Ensembling:** Interpolates base and fine-tuned weights (`alpha in {0.00, 0.35, 0.65, 1.00}`) for zero-regression selection.
   - **8-Fold Dihedral (`D4`) TTA:** Averages all 8 rotation/reflection symmetries and sweeps 11 thresholds `[0.42 .. 0.62]`.

4. **Phase IV — Collinear Bearing-Constrained DSU-MST Healing (`src/route_resilience/graph_analysis.py`)**
   - Morphological opening (`3x3`), noise filtering (`area >= 35 px`), and medial-axis thinning (`skimage.morphology.skeletonize`).
   - Traces 6-pixel dead-end bearing vectors and merges cross-component endpoints within `<= 55 px` and `<= 55 deg` collinearity using Kruskal's `DisjointSetUnion` (cycle-free).

5. **Phase V — Spatial Graph Criticality, Flood Rerouting & Headless Export (`graph_analysis.py`, `pipeline.py`)**
   - Converts healed 1-px skeletons into weighted NetworkX spatial graphs (`5.0 m/px`).
   - Computes approximate Betweenness Centrality (`k=300`) to highlight the Top-5 Gatekeeper Intersections.
   - Simulates a 45 px (225 m) flood zone along the main corridor, computes Dijkstra detours and travel-time delays (`8.333 m/s`), and runs 10-step gatekeeper ablation (`0% -> 50%`) to calculate **Resilience Index R** and **Resilience AUC**.
   - Exports `*_mask.png`, `*_occlusion.png`, `*_skeleton.png`, QGIS-ready `*_network.graphml`, `*_metrics.json`, and a 4-panel `*_dashboard.png`.

---

## Repository Structure

```text
route-resilience-isro-ps4/
├── docs/
│   ├── PIPELINE.pdf                  # Complete 5-phase architecture & study guide
│   └── ISRO_submission.pdf           # Official ISRO BAH PS-4 pitch & presentation deck
├── notebooks/
│   └── ultimate_model.ipynb          # Original end-to-end Kaggle execution notebook (with logs)
├── src/
│   └── route_resilience/
│       ├── __init__.py
│       ├── config.py                 # PipelineConfig, PathFinder, seeding & hardware setup
│       ├── data.py                   # DeepGlobeJPGDataset & Indian occlusion synthesis
│       ├── model.py                  # MiT-B2 + Double-DSC + CBAM + Detached Occlusion Gate
│       ├── losses.py                 # Direct Soft-IoU & multi-task CompositeRoadLoss
│       ├── evaluation.py             # 8-Fold D4 TTA, metrics & threshold calibration
│       ├── graph_analysis.py         # DSU-MST healing, centrality, flood rerouting & ablation
│       ├── pipeline.py               # Headless deliverable exporter (.png, .graphml, .json)
│       └── trainer.py                # Locked-BN fine-tuning & WiSE-FT weight interpolation
├── scripts/
│   ├── train.py                      # CLI for training / fine-tuning & TTA calibration
│   └── infer.py                      # CLI for batch/single-tile inference & graph export
├── data/                             # Place DeepGlobe train/valid or sample imagery here
├── weights/                          # Place pretrained or fine-tuned .pth checkpoints here
├── outputs/                          # Generated masks, skeletons, .graphml & dashboards
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare Data & Weights
- Download the [DeepGlobe Road Extraction Dataset](https://www.kaggle.com/datasets/balraj98/deepglobe-road-extraction-dataset) and place the `train/` folder inside `data/train/`.
- Place your trained checkpoint (e.g., `best_model.pth`) inside `weights/`.

### 3. Fine-Tune & Calibrate (CLI)
```bash
python scripts/train.py   --data-dir data/train   --weights weights/best_model.pth   --output-dir outputs   --epochs 4   --batch-size 4
```

### 4. Run Headless Inference & Resilience Analysis (CLI)
```bash
python scripts/infer.py   --input data/sample_images   --weights weights/best_model.pth   --output-dir outputs   --threshold 0.50
```

Alternatively, open `notebooks/ultimate_model.ipynb` directly on Kaggle (GPU T4) for one-click reproduction.

---

## Documentation

- **[Architecture & Pipeline Study Guide](docs/PIPELINE.pdf)** — Detailed phase connectors, tensor shapes, loss design, and technical rationale.
- **[ISRO BAH PS-4 Submission Deck](docs/ISRO_submission.pdf)** — Problem statement, innovation roadmap (SAR+Optical fusion, cascading failures, evacuation max-flow), technology stack, and implementation cost analysis.

---

## Team COSMIC PIRATES (IIT Kanpur)

- **Samdarsh Maurya** — Team Leader
- **Gavva Sree Neha Reddy** — Team Member
- **Kuldeep Turkar** — Team Member
- **Rajit Dhakad** — Team Member

## License

Released under the [MIT License](LICENSE).
