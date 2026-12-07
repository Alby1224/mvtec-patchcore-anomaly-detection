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

- **ResNet-50 (CNN):** Intermediate feature extraction from raw `layer2` and `layer3` activations (1,536-d patch tokens) with independent spatial average pooling (`3x3`, stride 1).
- **Swin Transformer (Swin-T):** Hierarchical *Shifted-Window Self-Attention* across Stage 2 and Stage 3 (576-d patch tokens — **2.67× more compact** than ResNet-50).

Both backbones are paired with **GPU-accelerated Greedy Minimax Coreset Subsampling** (ratio `0.10`, via seeded Johnson-Lindenstrauss random projection `d = 128`) and **Neighborhood Softmax Reweighting** (`b = 9`) to suppress specular false alarms while keeping pure GPU forward + distance search latency between **21.0 ms and 29.3 ms** (`49.1–81.8 ms` end-to-end with I/O).

---

## Benchmark Results (Tesla T4 GPU, 10% Full Coreset Banks + 5-Fold OOF)

All metrics are evaluated on standard MVTec AD splits (`train/good/` only during `fit()`; unseen nominals + flawed parts during evaluation). Thresholding strictly separates the **zero-leakage 5-Fold Out-of-Fold (OOF) Unsupervised Quantile** (`99.5%` quantile over held-out training nominals), the **Oracle F1 Upper Bound**, and the **Bayesian Factory Risk Optimal Threshold**.

| Category | Model | Image ROC-AUC | Pixel ROC-AUC | PRO AUC (`FPR <= 0.30`) | Oracle F1 (`tau`) | 5-Fold OOF Unsup. F1 (`tau`) | Bayes F1 (`tau`) | Compute Latency | E2E Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`metal_nut`** | ResNet-50 (CNN) | **99.90%** | 98.66% | **92.96%** | **0.995** (`17.02`) | **0.995** (`16.94`) | **0.995** (`16.92`) | 28.3 ms | 50.9 ms |
| **`metal_nut`** | Swin-T (ViT) | 98.63% | **98.69%** | 92.81% | 0.978 (`12.42`) | 0.949 (`14.76`) | 0.967 (`13.41`) | **21.0 ms** | **49.1 ms** |
| **`tile`** | ResNet-50 (CNN) | **100.00%** | 95.44% | 83.99% | **1.000** (`15.44`) | **1.000** (`15.37`) | **1.000** (`13.53`) | 29.3 ms | 65.7 ms |
| **`tile`** | Swin-T (ViT) | 99.93% | **96.33%** | **86.25%** | 0.994 (`15.19`) | 0.969 (`17.06`) | 0.994 (`13.76`) | **21.3 ms** | **63.8 ms** |
| **`transistor`** | ResNet-50 (CNN) | **99.29%** | **97.57%** | **94.18%** | **0.950** (`16.01`) | **0.935** (`17.01`) | **0.940** (`15.71`) | 27.5 ms | 81.8 ms |
| **`transistor`** | Swin-T (ViT) | 93.46% | 97.44% | 89.64% | 0.845 (`13.89`) | 0.545 (`16.74`) | 0.818 (`12.96`) | **21.1 ms** | **78.3 ms** |

*Latency breakdown:* **Compute Latency** isolates warmed-up GPU tensor forward + `cdist` search (`batch_size=1`); **E2E Latency** includes CPU image loading, resizing, host-to-device transfer, and Gaussian smoothing (`~12–20 parts/s` throughput).

### Extended Coreset Subsampling Ablation (`metal_nut ResNet-50` & `tile Swin-T`)

Running GPU-accelerated sequential greedy minimax across both inductive biases confirms that `1%–5%` compression preserves Image ROC-AUC (`99.76%–100.00%`) and stable connected-component **PRO AUC** (`92.84%–93.06%` on `metal_nut`; `86.34%–86.38%` on `tile`) while slashing VRAM footprint:

| Category | Model | Coreset Ratio | Bank Size | VRAM Footprint | Fit Time | Compute Latency | Image ROC-AUC | Pixel ROC-AUC | PRO AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`metal_nut`** | ResNet-50 | **1%** | 1,724 | 10.10 MB | 19.8 s | 9.9 ms | 99.76% | 98.57% | 92.84% |
| **`metal_nut`** | ResNet-50 | **5%** | 8,624 | 50.53 MB | 17.5 s | 16.3 ms | **99.95%** | **98.68%** | **93.06%** |
| **`metal_nut`** | ResNet-50 | **10%** (Default) | 17,248 | 101.06 MB | 27.4 s | 26.5 ms | 99.90% | 98.66% | 92.96% |
| **`tile`** | Swin-T | **1%** | 1,803 | 3.96 MB | 19.4 s | 15.3 ms | **100.00%** | 96.30% | 86.34% |
| **`tile`** | Swin-T | **5%** | 9,016 | 19.81 MB | 20.4 s | 17.9 ms | 99.93% | **96.36%** | **86.38%** |
| **`tile`** | Swin-T | **10%** (Default) | 18,032 | 39.62 MB | 31.8 s | 21.6 ms | 99.93% | 96.33% | 86.25% |

### Key Takeaways
1. **CNN vs. ViT Inductive Bias:** ResNet-50 excels on sharp high-frequency structural edges (`transistor`: **99.29% vs. 93.46% Image ROC-AUC**, **94.18% vs. 89.64% PRO AUC**). Swin-T outperforms on continuous planar textures (`tile`: **86.25% vs. 83.99% PRO AUC**, **96.33% vs. 95.44% Pixel ROC-AUC**) due to shifted-window self-attention.
2. **Compute & VRAM Scaling:** Swin-T's 576-d descriptors deliver a **23%–27% pure GPU compute speedup** (**21.0–21.3 ms** vs. **27.5–29.3 ms**) and **-60.8% VRAM footprint** (**39.62 MB** vs. **101.06 MB** at 10% coreset on 230 images), while overall end-to-end throughput (`49.1–81.8 ms`) is bounded by host disk I/O and preprocessing.
3. **5-Fold OOF Unsupervised Calibration & Bayesian Factory Risk:** Calibrating `tau_0.995` via **5-Fold Out-of-Fold (OOF)** across `train/good` eliminates in-sample nearest-neighbor bias completely (`TN = 22/22` on `metal_nut`, `TN = 33/33` on `tile`, `TN = 59–60/60` on `transistor`, zero false alarms), enabling ResNet-50 to reach **`0.995`** (`metal_nut`), **`1.000`** (`tile`), and **`0.935`** (`transistor`) without touching a single test label. Complementarily, minimizing factory expected risk ($\pi_0 = 0.98$, $\pi_1 = 0.02$, $C_{\text{FN}} = 100 \times C_{\text{FP}}$, effective penalty ratio $2.04:1$) achieves **`FN = 0` on `tile`**, `FN = 1` on `metal_nut` and `transistor` (ResNet-50), and cuts `transistor` Swin-T escapes from **11 down to 4**:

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
    D --> E["Training: JL Projection (128-d)\n+ GPU Greedy Minimax Coreset (10%)"]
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
│   ├── build_coreset_banks.py            # Rebuilds FP16 Coreset .pt banks locally via minimax
│   ├── download_models.py                # Fetches prebuilt FP16 Coreset banks from GitHub Releases
│   └── verify_fp16_precision.py          # Benchmarks FP32 vs FP16 score and heatmap drift
├── tests/
│   └── test_core.py                      # Unit & mathematical invariant tests for src/
├── notebooks/
│   ├── mvtec_industrial_anomaly_detection.ipynb  # Self-contained Kaggle GPU notebook (with outputs)
│   └── kernel-metadata.json              # Kaggle kernel configuration
├── deliverables/
│   └── benchmarks/
│       ├── benchmark_summary.csv         # Full 3-category benchmark metrics
│       ├── ablation_summary.csv          # Extended Coreset sensitivity table (metal_nut + tile)
│       ├── fp16_full_bank_verification.csv # Full-dataset Kaggle FP32 vs FP16 verification
│       ├── fp16_precision_verification.csv # Local gallery FP32 vs FP16 precision check table
│       ├── eda_summary.csv               # MVTec category split statistics
│       └── kaggle_eval_cache.npz         # Exact Tesla T4 test scores & 28x28 grids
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

### 1. Clone, Install Dependencies & Run Unit Tests
```bash
git clone https://github.com/Alby1224/mvtec-patchcore-anomaly-detection.git
cd mvtec-patchcore-anomaly-detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 2. Prebuilt FP16 Coreset Memory Banks (`models/*.pt`)
The six full 10% Coreset banks (`16,699–18,032` patches per category) are quantized to `float16` (reducing total size from **418.80 MiB** in `float32` to **209.40 MiB**, or **174.61 MiB** compressed in `coreset_banks_fp16.zip`) and distributed via **GitHub Releases (`v1.0.0`)**:

- **Automatic Download:** Running `Live Neural Inference` in the Streamlit dashboard automatically fetches `coreset_banks_fp16.zip` into `models/` on first use (with a sidebar download button as well).
- **Manual CLI Download:**
  ```bash
  python execution/download_models.py
  ```
- **Offline Fallback / Full Rebuild:** If `.pt` banks are absent, Streamlit either serves exact precomputed Kaggle benchmark outputs (`kaggle_eval_cache.npz`) or falls back with an explicit warning to 3 nominal samples in `data/sample_images/`. To rebuild full 10% banks locally from MVTec AD, extract categories into `data/raw/mvtec/` and run:
  ```bash
  python execution/build_coreset_banks.py --data-dir data/raw/mvtec --ratio 0.10
  ```

#### Empirical FP32 vs. FP16 Precision Verification
Full-dataset verification in the Kaggle notebook (`fp16_full_bank_verification.csv`, evaluating all `100–117` test images against the `16,699–18,032` patch Coreset banks) confirms negligible quantization drift:

| Category | Backbone | Test Images | Bank Patches | Mean $\lvert\Delta S\rvert$ | Max $\lvert\Delta S\rvert$ | Mean Rel. Drift | Decision Agreement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`metal_nut`** | ResNet-50 | 115 | 17,248 | `0.001620` | `0.165207` | `0.00795%` | **99.13%** |
| **`metal_nut`** | Swin-T | 115 | 17,248 | `0.000901` | `0.059242` | `0.00559%` | **99.13%** |
| **`tile`** | ResNet-50 | 117 | 18,032 | `0.000548` | `0.027639` | `0.00343%` | **100.00%** |
| **`tile`** | Swin-T | 117 | 18,032 | `0.000190` | `0.001020` | `0.00126%` | **99.15%** |
| **`transistor`** | ResNet-50 | 100 | 16,699 | `0.001330` | `0.099804` | `0.00733%` | **99.00%** |
| **`transistor`** | Swin-T | 100 | 16,699 | `0.001343` | `0.089403` | `0.01034%` | **99.00%** |

Local sanity verification on curated gallery subsets (`fp16_precision_verification.csv`, 10 samples/category, `2,352` patches) yields **100.0% decision agreement** and mean relative drift `<= 0.0124%` via `python execution/verify_fp16_precision.py`.

### 3. Launch the Interactive Dashboard
```bash
streamlit run execution/app_streamlit.py
```
On Windows, you can also double-click `run_app.bat`.

#### Dashboard Capabilities:
1. **Live Quality Inspector:** 4-panel visual inspection (optical frame, ground-truth mask, anomaly heatmap, blended overlay) with PASS/REJECT decision and telemetry. Live Neural Inference and Custom Uploads lock thresholding strictly to the zero-leakage 5-Fold OOF Unsupervised Quantile (disabling manual/oracle selection).
2. **Comparative Model Arena:** Side-by-side ResNet-50 vs. Swin-T spatial focus and latency breakdown aligned with the selected threshold strategy.
3. **Bayesian Risk Simulator:** Interactive cost matrix ($C_{\text{FN}}$ vs. $C_{\text{FP}}$ and $\pi_1$) computing real empirical factory loss curves and confusion matrices directly from `kaggle_eval_cache.npz`.
4. **Benchmark & Ablation Analytics:** Live rendering of `benchmark_summary.csv` and extended `ablation_summary.csv` (including PRO AUC).

---

## License

Released under the [MIT License](LICENSE).
