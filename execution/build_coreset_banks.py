"""Build serialized FP16 PatchCore Coreset memory banks from nominal MVTec AD training images.

Uses `src.dataset.find_mvtec_root()` (or `--data-dir`) and `src.patchcore.PatchCore`
sequential greedy minimax selection to avoid suboptimal batched approximations.
"""

import argparse
from pathlib import Path
import sys
import time

from PIL import Image
import torch
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import find_mvtec_root
from src.models import ResNet50FeatureExtractor, SwinTransformerFeatureExtractor
from src.patchcore import PatchCore


def build_bank_for_category(
    cat: str,
    model_type: str,
    data_root: Path,
    output_dir: Path,
    coreset_ratio: float = 0.10,
    max_patches: int = 0,
) -> None:
    """Extract patch embeddings from `train/good` and persist an FP16 Coreset bank."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dir = data_root / cat / "train" / "good"
    imgs = sorted(train_dir.glob("*.png"))

    if not imgs:
        print(f"[{cat.upper()}] Skipping: no training images found in {train_dir}")
        return

    print(f"\n{'=' * 60}")
    print(f"Building Bank: {cat.upper()} | {model_type} | Images={len(imgs)} | Device={device}")
    print(f"{'=' * 60}")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if "Swin" in model_type:
        backbone = SwinTransformerFeatureExtractor()
        model_tag = "swin"
    else:
        backbone = ResNet50FeatureExtractor()
        model_tag = "resnet"

    engine = PatchCore(backbone=backbone, coreset_ratio=coreset_ratio, device=device)

    t0 = time.time()
    feats_list = []
    batch_size = 16
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            batch_paths = imgs[i : i + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as im:
                    tensors.append(tf(im.convert("RGB")))
            batch_tensor = torch.stack(tensors).to(device)
            f = engine.backbone(batch_tensor)
            _, C, _, _ = f.shape
            feats_list.append(f.permute(0, 2, 3, 1).reshape(-1, C).cpu())

    all_features = torch.cat(feats_list, dim=0)
    total_patches = all_features.shape[0]
    target_size = max(1, int(total_patches * coreset_ratio))
    if max_patches > 0:
        target_size = min(max_patches, target_size)

    print(f"Extracted {total_patches:,} patches in {time.time() - t0:.2f}s. Running sequential greedy minimax -> {target_size:,}...")

    t_core = time.time()
    coreset_bank = engine._coreset_subsampling(all_features, ratio=coreset_ratio, target_size=target_size, seed=42)
    print(f"Coreset selected in {time.time() - t_core:.2f}s | Shape: {tuple(coreset_bank.shape)}")

    out_file = output_dir / f"coreset_{model_tag}_{cat}.pt"
    torch.save(coreset_bank.cpu().half(), out_file)
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"Saved FP16 bank: {out_file.name} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FP16 PatchCore Coreset banks.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Root directory containing category folders.")
    parser.add_argument("--ratio", type=float, default=0.10, help="Coreset subsampling ratio (default: 0.10).")
    parser.add_argument("--max-patches", type=int, default=0, help="Optional hard cap on bank patches (0 = no cap).")
    args = parser.parse_args()

    data_root = args.data_dir if args.data_dir is not None else find_mvtec_root()
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using dataset root: {data_root}")
    for cat in ("metal_nut", "tile", "transistor"):
        for model_name in ("Swin-T", "ResNet-50"):
            build_bank_for_category(
                cat=cat,
                model_type=model_name,
                data_root=data_root,
                output_dir=models_dir,
                coreset_ratio=args.ratio,
                max_patches=args.max_patches,
            )


if __name__ == "__main__":
    main()
