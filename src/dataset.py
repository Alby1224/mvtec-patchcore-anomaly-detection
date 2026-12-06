import os
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def find_mvtec_root() -> Path:
    """
    Dynamically locates the MVTec AD dataset directory across Kaggle cloud
    environments and local setups.
    """
    if os.path.exists("/kaggle/input"):
        for root, dirs, _ in os.walk("/kaggle/input"):
            for c in dirs:
                if os.path.exists(os.path.join(root, c, "train", "good")):
                    return Path(root)

    candidates = [
        Path("/kaggle/input/mvtec-ad"),
        Path("/kaggle/input/mvtecad-mvtec-anomaly-detection/mvtec_anomaly_detection"),
        Path("/kaggle/input/mvtecad-mvtec-anomaly-detection"),
        Path(__file__).resolve().parent.parent / "data" / "raw" / "mvtec",
        Path(__file__).resolve().parent.parent / "data" / "raw",
        Path(__file__).resolve().parent.parent / "data" / "sample_images",
    ]
    for c in candidates:
        if c.exists():
            for cat in ["metal_nut", "tile", "transistor"]:
                if (c / cat / "train" / "good").exists():
                    return c
    raise FileNotFoundError(
        "MVTec AD dataset root not found. Expected 'train/good' inside "
        "data/raw/mvtec/<category> or data/sample_images/<category>."
    )


class MVTecDataset(Dataset):
    """
    PyTorch Dataset for MVTec Anomaly Detection (MVTec AD).
    Loads nominal images for unsupervised training and mixed (nominal + flawed)
    images with pixel-level ground-truth masks for evaluation.
    """
    def __init__(
        self,
        category: str,
        split: str = "train",
        root_dir: Optional[str] = None,
        img_size: int = 224,
    ):
        super().__init__()
        self.category = category
        self.split = split
        self.img_size = img_size

        if root_dir is not None:
            self.category_dir = Path(root_dir) / category
        else:
            self.category_dir = find_mvtec_root() / category

        # Standard ImageNet normalization pipeline
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        # Binary ground-truth mask transform
        self.mask_transform = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

        self.samples = self._load_samples()

    def _load_samples(self) -> List[Dict]:
        samples = []
        split_dir = self.category_dir / self.split

        if not split_dir.exists():
            return samples

        if self.split == "train":
            # Training split strictly contains conforming nominal samples
            good_dir = split_dir / "good"
            if good_dir.exists():
                for p in sorted(good_dir.glob("*.png")):
                    samples.append({
                        "img_path": str(p),
                        "label": 0,
                        "mask_path": None,
                        "defect": "good"
                    })
        else:
            # Test split contains conforming parts and labeled defect sub-folders
            for defect_dir in sorted(split_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                d_type = defect_dir.name
                is_anom = int(d_type != "good")

                for p in sorted(defect_dir.glob("*.png")):
                    mask_path = None
                    if is_anom:
                        gt_dir = self.category_dir / "ground_truth" / d_type
                        cand_mask = gt_dir / f"{p.stem}_mask.png"
                        if cand_mask.exists():
                            mask_path = str(cand_mask)

                    samples.append({
                        "img_path": str(p),
                        "label": is_anom,
                        "mask_path": mask_path,
                        "defect": d_type
                    })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, str, str]:
        item = self.samples[idx]
        with Image.open(item["img_path"]) as img_f:
            img = img_f.convert("RGB")
        img_t = self.transform(img)

        # Ground-truth binary mask handling
        if item["mask_path"] is not None and os.path.exists(item["mask_path"]):
            with Image.open(item["mask_path"]) as mask_f:
                mask_img = mask_f.convert("L")
            mask_t = (self.mask_transform(mask_img) > 0.5).float()
        else:
            mask_t = torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)

        return img_t, item["label"], mask_t, item["img_path"], item["defect"]


def get_dataloaders(
    category: str,
    root_dir: Optional[str] = None,
    batch_size: int = 16,
    img_size: int = 224,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    train_dataset = MVTecDataset(category=category, split="train", root_dir=root_dir, img_size=img_size)
    test_dataset = MVTecDataset(category=category, split="test", root_dir=root_dir, img_size=img_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, test_loader
