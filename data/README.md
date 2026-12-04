# Dataset Directory Guide

This directory stores sample imagery for local testing and interactive dashboard inspection:

- **`industrial_test_gallery/`**: Curated MVTec AD test samples (`test/` images paired with pixel-accurate binary `ground_truth/` masks) across `metal_nut`, `tile`, and `transistor`. Used directly by the Streamlit dashboard for live visual inspection.
- **`sample_images/`**: Lightweight local subset (`train/good/` nominal references + sample test cases and masks) enabling zero-config offline fallback when serialized Coreset memory banks are absent.

## Reproducing the Full Benchmark Dataset

The full MVTec Anomaly Detection dataset (~5 GB) is excluded from Git version control.

1. Download **MVTec AD** from the official source ([mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad)) or Kaggle (`thtuan/mvtecad-mvtec-anomaly-detection`).
2. Extract the categories (`metal_nut/`, `tile/`, `transistor/`) into `data/raw/mvtec/` (or run `notebooks/mvtec_industrial_anomaly_detection.ipynb` directly on Kaggle GPU).
3. To rebuild the local FP16 Coreset banks from full training sets (`train/good/`):
   ```bash
   python execution/build_coreset_banks.py
   ```
