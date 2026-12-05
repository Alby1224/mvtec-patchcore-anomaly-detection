"""Verify numerical drift between native FP32 and FP16-quantized PatchCore memory banks.

Extracts fresh FP32 patch embeddings from local nominal training samples,
quantizes a copy to float16 -> float32 (matching the serialized Release banks),
and compares image-level anomaly scores, PASS/REJECT decisions, and 2D heatmaps
across all available test images in `data/industrial_test_gallery/`.
"""

from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import ResNet50FeatureExtractor, SwinTransformerFeatureExtractor


# Reference decision thresholds aligned with the live CPU configuration
REFERENCE_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "metal_nut": {"ResNet-50": 17.5000, "Swin-T": 13.9000},
    "tile": {"ResNet-50": 14.5000, "Swin-T": 16.5000},
    "transistor": {"ResNet-50": 15.5000, "Swin-T": 14.0000},
}


def compute_score_and_map(
    patches: torch.Tensor,
    bank_f32: torch.Tensor,
    h_feat: int,
    w_feat: int,
) -> Tuple[float, np.ndarray]:
    """Compute Roth et al. (2022) Eq. 6-7 reweighted score and upsampled 2D distance map."""
    dists = torch.cdist(patches, bank_f32, p=2)
    min_d, _ = torch.min(dists, dim=1)
    s_star, max_idx = torch.max(min_d, dim=0)

    b = min(9, bank_f32.shape[0])
    top_b, _ = torch.topk(dists[max_idx], k=b, largest=False)
    max_d = torch.max(top_b)
    weights = torch.exp(top_b - max_d)
    w_star = 1.0 - (torch.exp(s_star - max_d) / (torch.sum(weights) + 1e-8))
    score = float((w_star * s_star).item())

    dist_map = min_d.reshape(1, 1, h_feat, w_feat)
    amap = F.interpolate(dist_map, size=(224, 224), mode="bilinear", align_corners=False).squeeze().numpy()
    return score, amap


def collect_test_images(cat: str) -> List[Path]:
    """Collect curated test images for the category."""
    for base in ("industrial_test_gallery", "sample_images"):
        test_dir = PROJECT_ROOT / "data" / base / cat / "test"
        if test_dir.exists():
            imgs = sorted(test_dir.rglob("*.png"))
            if imgs:
                return imgs
    return []


def main() -> None:
    device = torch.device("cpu")
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    backbones = {
        "ResNet-50": ResNet50FeatureExtractor().to(device).eval(),
        "Swin-T": SwinTransformerFeatureExtractor().to(device).eval(),
    }

    records = []
    print("=" * 76)
    print("FP32 vs. FP16 CORESET PRECISION VERIFICATION")
    print("=" * 76)

    for cat in ("metal_nut", "tile", "transistor"):
        train_dir = PROJECT_ROOT / "data" / "sample_images" / cat / "train" / "good"
        train_imgs = sorted(train_dir.glob("*.png"))
        test_imgs = collect_test_images(cat)
        if not train_imgs or not test_imgs:
            print(f"[{cat.upper()}] Skipping: missing train or test images.")
            continue

        for model_name, backbone in backbones.items():
            # 1. Extract native FP32 reference bank
            feats_list = []
            with torch.no_grad():
                for p in train_imgs:
                    t = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
                    f = backbone(t)
                    feats_list.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu())

            bank_fp32 = torch.cat(feats_list, dim=0).float()
            bank_fp16 = bank_fp32.half().float()

            tau = REFERENCE_THRESHOLDS[cat][model_name]
            abs_diffs = []
            rel_diffs = []
            map_mae_list = []
            agreements = 0

            # 2. Evaluate all test images under both precisions
            with torch.no_grad():
                for tp in test_imgs:
                    t = tf(Image.open(tp).convert("RGB")).unsqueeze(0).to(device)
                    f = backbone(t)
                    _, C, H_f, W_f = f.shape
                    patches = f.permute(0, 2, 3, 1).reshape(-1, C).cpu()

                    s32, m32 = compute_score_and_map(patches, bank_fp32, H_f, W_f)
                    s16, m16 = compute_score_and_map(patches, bank_fp16, H_f, W_f)

                    diff = abs(s32 - s16)
                    abs_diffs.append(diff)
                    rel_diffs.append((diff / max(abs(s32), 1e-8)) * 100.0)
                    map_mae_list.append(float(np.mean(np.abs(m32 - m16))))
                    if (s32 >= tau) == (s16 >= tau):
                        agreements += 1

            mean_abs = float(np.mean(abs_diffs))
            max_abs = float(np.max(abs_diffs))
            mean_rel = float(np.mean(rel_diffs))
            mean_map_mae = float(np.mean(map_mae_list))
            agree_pct = (agreements / len(test_imgs)) * 100.0

            print(
                f"[{cat.upper():10s}] {model_name:9s} | N={len(test_imgs):2d} | "
                f"Mean |dS|={mean_abs:.6f} | Max |dS|={max_abs:.6f} | "
                f"Rel={mean_rel:.5f}% | Agree={agree_pct:.1f}%"
            )

            records.append({
                "Category": cat,
                "Model": model_name,
                "Test Samples": len(test_imgs),
                "Bank Patches": bank_fp32.shape[0],
                "Mean |Delta Score|": round(mean_abs, 6),
                "Max |Delta Score|": round(max_abs, 6),
                "Mean Rel. Drift (%)": round(mean_rel, 5),
                "Heatmap MAE": round(mean_map_mae, 6),
                "Decision Agreement (%)": round(agree_pct, 2),
            })

    df = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "deliverables" / "benchmarks" / "fp16_precision_verification.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print("\nSaved verification table:", out_csv)


if __name__ == "__main__":
    main()
