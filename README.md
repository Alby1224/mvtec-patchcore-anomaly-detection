# Industrial Visual Anomaly Detection & Defect Localization

**PatchCore with Greedy Coreset Subsampling: ResNet-50 (CNN) vs. Swin-T (Hierarchical ViT) on MVTec AD**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Author:** Alberto Mergoni — Master of Science in Data Science, University of Verona (UniVR)  
> **Kaggle GPU Notebook:** [albertomergoni/mvtec-patchcore-vit-anomaly-detection](https://www.kaggle.com/code/albertomergoni/mvtec-patchcore-vit-anomaly-detection)  
> **Benchmark Dataset:** [MVTec Anomaly Detection (MVTec AD)](https://www.mvtec.com/company/research/datasets/mvtec-ad)

---

## Dashboard Previews

<p align="center">
  <img src="assets/preview_inspector.png" alt="Live Quality Inspector & Defect Heatmap" width="95%" />
</p>

| Comparative Model Arena (ResNet-50 vs. Swin-T) | Bayesian Asymmetric Risk Simulator |
| :---: | :---: |
| <img src="assets/preview_arena.png" alt="Comparative Model Arena" width="100%" /> | <img src="assets/preview_bayesian.png" alt="Bayesian Risk Simulator" width="100%" /> |

<p align="center">
  <img src="assets/preview_analytics.png" alt="Benchmark & PRO AUC Analytics" width="95%" />
</p>

---

## Executive Summary

High-throughput manufacturing lines produce mostly conforming parts (~98%), while real defects—micro-cracks, bent pins, machining burrs, oil stains—are rare and unpredictable (*open-set*). Standard supervised classifiers break under extreme class imbalance, and generative Convolutional Autoencoders suffer from MSE edge blurring (false positives) and defect reconstruction leakage (false negatives).

I implemented an unsupervised, **one-class** anomaly detection and pixel-level localization pipeline based on **PatchCore** (Roth et al., 2022), comparing two distinct inductive biases across three orthogonal industrial domains (`metal_nut`, `tile`, `transistor`):

- **ResNet-50 (CNN):** Intermediate feature extraction from raw `layer2` and `layer3` activations (1536-d patch tokens) with independent spatial average pooling (`3x3`, stride 1).
- **Swin Transformer (Swin-T):** Hierarchical *Shifted-Window Self-Attention* across Stage 2 and Stage 3 (576-d patch tokens — **2.67× more compact** than ResNet-50).

Both backbones are paired with **Greedy Minimax Coreset Subsampling** ($\alpha = 0.10$, accelerated via seeded Johnson-Lindenstrauss random projection $d=128$) and **Neighborhood Softmax Reweighting** ($b=9$) to suppress specular false alarms while preserving sub-80ms GPU inference latency.

---

## Benchmark Results (Tesla T4 GPU)

All metrics are evaluated on standard MVTec AD splits (`train/good/` only during `fit()`; unseen nominals + flawed parts during evaluation). Thresholding strictly separates the **zero-leakage Unsupervised Industrial Quantile** ($\tau_{0.995}$ on training nominals) from the **Oracle F<sub>1</sub> Bound**.

| Category | Model | Image ROC-AUC | Pixel ROC-AUC | PRO AUC (`FPR <= 0.30`) | Oracle F<sub>1</sub> (τ<sub>oracle</sub>) | Unsupervised F<sub>1</sub> (τ<sub>0.995</sub>) | GPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`metal_nut`** | ResNet-50 (CNN) | **99.85%** | 98.66% | 89.53% | 0.989 (`15.24`) | 0.894 (`12.58`) | 53.7 ms |
| **`metal_nut`** | Swin-T (ViT) | 98.97% | **98.69%** | **90.22%** | 0.973 (`11.56`) | 0.894 (`8.92`) | **50.1 ms** |
| **`tile`** | ResNet-50 (CNN) | **100.00%** | 95.44% | 77.78% | 1.000 (`14.44`) | 0.836 (`10.28`) | 126.3 ms |
| **`tile`** | Swin-T (ViT) | 99.93% | **96.33%** | **82.95%** | 0.994 (`14.28`) | **0.840** (`7.08`) | **60.5 ms** |
| **`transistor`** | ResNet-50 (CNN) | **99.25%** | **97.57%** | **93.61%** | **0.951** (`14.81`) | **0.593** (`12.30`) | 131.2 ms |
| **`transistor`** | Swin-T (ViT) | 92.96% | 97.44% | 85.98% | 0.841 (`13.26`) | 0.571 (`9.11`) | **77.5 ms** |

### Coreset Subsampling Ablation Study (`metal_nut`, ResNet-50)

Including **Per-Region Overlap (PRO AUC)** exposes fine-grained defect degradation at 1% compression that aggregate Pixel ROC-AUC masks (`98.57%` vs `98.68%`):

| Coreset Ratio ($\alpha$) | Bank Size | VRAM Footprint | Fit Time | Inference Latency | Image ROC-AUC | Pixel ROC-AUC | PRO AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1%** | 1,724 | 10.10 MB | 90.3 s | 10.0 ms | 99.95% | 98.57% | **84.50%** |
| **5%** | 8,624 | 50.53 MB | 369.9 s | 16.1 ms | 99.95% | 98.68% | **90.56%** |
| **10%** (Default) | 17,248 | 101.06 MB | 766.2 s | 23.6 ms | 99.85% | 98.66% | **89.53%** |

### Key Takeaways
1. **CNN vs. ViT Inductive Bias:** ResNet-50 excels on sharp high-frequency structural edges (`transistor`: **99.25% vs. 92.96% Image ROC-AUC**, **93.61% vs. 85.98% PRO AUC**). Swin-T outperforms on continuous planar textures (`tile`: **82.95% vs. 77.78% PRO AUC**) due to non-local shifted-window attention.
2. **Latency & Memory Scaling:** Swin-T's 576-d descriptors deliver a **1.7×–2.1× GPU speedup** on memory-bound categories (`60.5 ms` vs. `126.3 ms` on `tile`).
3. **Bayesian Asymmetric Factory Risk:** Operating thresholds can also be optimized via expected factory risk minimization incorporating realistic base rates ($\pi_0 = 0.98$, $\pi_1 = 0.02$) and asymmetric error costs ($C_{\text{FN}} = 10 \times C_{\text{FP}}$):

```math
\mathcal{R}_{\text{factory}}(\tau) = C_{\text{FP}} \cdot \pi_0 \cdot \text{FPR}(\tau) + C_{\text{FN}} \cdot \pi_1 \cdot \text{FNR}(\tau)
```

---

## System Architecture

```mermaid
flowchart LR
    A["Input Image (224x224)"] --> B["Frozen Backbone\n(ResNet-50 / Swin-T)"]
    B --> C["Stage 2 + Stage 3\nIndependent AvgPool (3x3)"]
    C --> D["Bilinear Align & Concat\n(28x28x1536 or 28x28x576)"]
    D --> E["Training: JL Projection (128-d)\n+ Greedy Minimax Coreset (10%)"]
    E --> F["FP16 Memory Bank (.pt)"]
    D --> G["Inference: k-NN Distance (cdist)\n+ Softmax Reweighting (b=9)"]
    F --> G
    G --> H["Image Score + Threshold\n(PASS / REJECT)"]
    G --> I["2D Upsample + Gaussian Filter\n(Defect Heatmap)"]
```

---

## Repository Structure

```text
mvtec-patchcore-anomaly-detection/
├── assets/                               # Dashboard preview screenshots for documentation
├── src/                                  # Core PyTorch & metrology modules
│   ├── __init__.py
│   ├── dataset.py                        # MVTecDataset loader with NEAREST mask resizing
│   ├── models.py                         # ResNet-50 & Swin-T multi-scale feature extractors
│   ├── patchcore.py                      # PatchCore engine (JL Coreset, cdist, w* reweighting)
│   ├── metrics.py                        # Image/Pixel ROC-AUC, PRO AUC, Quantile & Bayesian risk
│   └── visualization.py                  # Heatmaps, overlays, barplots & failure inspection grids
├── execution/                            # Runnable applications & utilities
│   ├── app_streamlit.py                  # Interactive Quality Inspector & Model Arena dashboard
│   ├── build_coreset_banks.py            # Rebuilds FP16 Coreset .pt banks locally from train/good
│   ├── download_models.py                # Fetches prebuilt FP16 Coreset banks from GitHub Releases
│   └── verify_fp16_precision.py          # Benchmarks FP32 vs FP16 score and heatmap drift
├── notebooks/
│   ├── mvtec_industrial_anomaly_detection.ipynb  # Self-contained Kaggle GPU notebook
│   └── kernel-metadata.json              # Kaggle kernel configuration
├── deliverables/
│   └── benchmarks/
│       ├── benchmark_summary.csv         # Full 3-category benchmark metrics
│       ├── ablation_summary.csv          # Coreset ratio sensitivity table (1%, 5%, 10%)
│       └── fp16_precision_verification.csv  # Empirical FP32 vs FP16 precision check table
├── data/
│   ├── industrial_test_gallery/          # Curated test samples & binary masks for UI inspection
│   ├── sample_images/                    # Lightweight local samples for zero-config fallback
│   └── README.md                         # Instructions to reproduce the full MVTec AD dataset
├── models/                               # Destination folder for serialized FP16 Coreset banks (.pt)
├── requirements.txt
├── run_app.bat                           # Windows launcher
├── LICENSE
└── README.md
```

---

## Quickstart & Reproducibility

### 1. Clone and Install Dependencies
```bash
git clone https://github.com/Alby1224/mvtec-patchcore-anomaly-detection.git
cd mvtec-patchcore-anomaly-detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Prebuilt FP16 Coreset Memory Banks (`models/*.pt`)
To keep Git history lightweight while preserving full-dataset fidelity, the six serialized Coreset banks are quantized to `float16` (reducing total storage from **257.79 MB** in `float32` to **128.90 MB**, or **107.31 MB** compressed in `coreset_banks_fp16.zip`) and distributed via **GitHub Releases (`v1.0.0`)**:

- **Automatic Download:** Running `Live Neural Inference (CPU)` in the Streamlit dashboard automatically fetches `coreset_banks_fp16.zip` into `models/` on first use (with a one-click sidebar button as well).
- **Manual CLI Download:**
  ```bash
  python execution/download_models.py
  ```
- **Offline Fallback / Rebuild:** If offline without `.pt` files, Streamlit falls back cleanly to `data/sample_images/` (3 reference samples per category) or calibrated benchmark mode. To rebuild full banks from scratch using the complete MVTec AD dataset, place the categories in `data/sample_images/` and run:
  ```bash
  python execution/build_coreset_banks.py
  ```

#### Empirical FP32 vs. FP16 Precision Verification
To verify that halving memory bank precision introduces zero operational degradation, [`verify_fp16_precision.py`](execution/verify_fp16_precision.py) extracts native `FP32` patch descriptors from local nominal training frames, quantizes a duplicate bank to `FP16` (promoted back to `float32` during `cdist`), and evaluates all curated test images across every category and backbone (`deliverables/benchmarks/fp16_precision_verification.csv`):

```bash
python execution/verify_fp16_precision.py
```

| Category | Backbone | Test Images | Mean $\lvert \Delta S \rvert$ | Max $\lvert \Delta S \rvert$ | Mean Rel. Drift | Heatmap MAE | PASS/REJECT Agreement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`metal_nut`** | ResNet-50 | 10 | `0.000322` | `0.002199` | `0.00138%` | `0.000203` | **100.0%** |
| **`metal_nut`** | Swin-T | 10 | `0.000343` | `0.001158` | `0.00205%` | `0.000366` | **100.0%** |
| **`tile`** | ResNet-50 | 10 | `0.000328` | `0.001211` | `0.00147%` | `0.000213` | **100.0%** |
| **`tile`** | Swin-T | 10 | `0.000490` | `0.001106` | `0.00201%` | `0.000331` | **100.0%** |
| **`transistor`** | ResNet-50 | 10 | `0.000179` | `0.000566` | `0.00095%` | `0.000205` | **100.0%** |
| **`transistor`** | Swin-T | 10 | `0.000216` | `0.000425` | `0.00144%` | `0.000330` | **100.0%** |

Across all 60 model-image evaluations, mean score drift remains under `0.0021%` with **100.0% decision agreement**, validating `FP16` serialization for portable distribution.

### 3. Launch the Interactive Dashboard
```bash
streamlit run execution/app_streamlit.py
```
On Windows, you can also double-click `run_app.bat`.

#### Dashboard Capabilities:
1. **Live Quality Inspector:** 4-panel visual inspection (optical frame, ground-truth mask, anomaly heatmap, blended overlay) with PASS/REJECT decision and safety margin.
2. **Comparative Model Arena:** Side-by-side ResNet-50 vs. Swin-T spatial focus and CPU inference timing.
3. **Bayesian Risk Simulator:** Interactive cost matrix (C<sub>FN</sub> vs. C<sub>FP</sub>) showing optimal threshold shifts against factory priors.
4. **Benchmark & Ablation Analytics:** Live rendering of `benchmark_summary.csv` and `ablation_summary.csv` (including PRO AUC).

---

## License

Released under the [MIT License](LICENSE).
