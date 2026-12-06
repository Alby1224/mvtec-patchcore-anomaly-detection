import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from typing import Optional, Tuple


class PatchCore:
    """
    PatchCore Engine for Unsupervised Anomaly Detection & Defect Localization.
    Supports arbitrary PyTorch backbones, GPU-accelerated greedy minimax coreset
    subsampling, Roth et al. (2022) Eq. 6-7 neighborhood softmax reweighting,
    and continuous 2D anomaly heatmap rendering.
    """
    def __init__(
        self,
        backbone: torch.nn.Module,
        coreset_ratio: float = 0.10,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        gaussian_sigma: float = 4.0,
    ):
        self.backbone = backbone.to(device)
        self.coreset_ratio = coreset_ratio
        self.device = device
        self.gaussian_sigma = gaussian_sigma
        self.memory_bank: Optional[torch.Tensor] = None

    @torch.no_grad()
    def fit(self, train_loader) -> int:
        """
        Builds the Nominal Memory Bank from conforming training samples.
        Applies Greedy Coreset Minimax selection to downsample the patch manifold.
        """
        self.backbone.eval()
        features_list = []

        for imgs, _, _, _, _ in train_loader:
            imgs = imgs.to(self.device)
            feats = self.backbone(imgs)
            _, C, _, _ = feats.shape
            feats_flat = feats.permute(0, 2, 3, 1).reshape(-1, C)
            features_list.append(feats_flat.cpu())

        if len(features_list) == 0:
            raise ValueError("No features extracted: train_loader yielded 0 samples.")

        all_features = torch.cat(features_list, dim=0)
        total_patches = all_features.shape[0]

        if self.coreset_ratio < 1.0:
            subsampled_features = self._coreset_subsampling(all_features, self.coreset_ratio)
        else:
            subsampled_features = all_features

        self.memory_bank = subsampled_features.to(self.device)
        return total_patches

    def _coreset_subsampling(
        self,
        features: torch.Tensor,
        ratio: float,
        target_size: Optional[int] = None,
        seed: int = 42,
    ) -> torch.Tensor:
        """
        Sequential Greedy k-Center Minimax Selection with Johnson-Lindenstrauss
        Random Projection (seeded locally, executed on `self.device`).
        """
        N, D = features.shape
        if target_size is None:
            target_size = max(1, int(N * ratio))
        if target_size >= N:
            return features

        proj_dim = min(128, D)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        proj_matrix = torch.randn(D, proj_dim, generator=gen) / np.sqrt(proj_dim)

        feats_dev = features.to(self.device)
        features_proj = torch.matmul(feats_dev, proj_matrix.to(self.device))

        selected_indices = []
        first_idx = int(torch.argmax(torch.norm(features_proj, dim=1)).item())
        selected_indices.append(first_idx)

        min_distances = torch.norm(features_proj - features_proj[first_idx], dim=1)

        for _ in range(1, target_size):
            next_idx = int(torch.argmax(min_distances).item())
            selected_indices.append(next_idx)
            new_distances = torch.norm(features_proj - features_proj[next_idx], dim=1)
            min_distances = torch.minimum(min_distances, new_distances)

        return features[selected_indices]

    @torch.no_grad()
    def predict_with_grid(
        self,
        img_tensor: torch.Tensor,
        original_size: Tuple[int, int] = (224, 224),
        reweight: bool = True,
        b_neighbors: int = 9,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Runs single-image inference and returns image score, smoothed anomaly map,
        and raw pre-upsample patch-distance grid (H_f, W_f).
        """
        self.backbone.eval()
        if self.memory_bank is None:
            raise ValueError("Memory bank not initialized. Call fit() before predict_image().")

        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        elif img_tensor.dim() != 4 or img_tensor.shape[0] != 1:
            raise ValueError(f"Expected single image (3, H, W) or (1, 3, H, W), got {tuple(img_tensor.shape)}.")

        img_tensor = img_tensor.to(self.device)
        bank = self.memory_bank.to(self.device).float()

        feats = self.backbone(img_tensor)
        _, C, H_f, W_f = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(-1, C)

        dist_matrix = torch.cdist(patches, bank, p=2)
        min_dists, min_indices = torch.min(dist_matrix, dim=1)
        s_star, max_patch_idx = torch.max(min_dists, dim=0)

        # Roth et al. (2022) Eq. 6 & 7: Neighborhood Softmax Reweighting over N_b(m*)
        if reweight and bank.shape[0] > 1 and b_neighbors > 1:
            m_star_idx = int(min_indices[max_patch_idx].item())
            b = min(b_neighbors, bank.shape[0])
            m_star_dists = torch.cdist(bank[m_star_idx : m_star_idx + 1], bank, p=2).squeeze(0)
            _, nb_indices = torch.topk(m_star_dists, k=b, largest=False)
            nb_dists = dist_matrix[max_patch_idx, nb_indices]
            max_d = torch.max(nb_dists)
            weights = torch.exp(nb_dists - max_d)
            w_star = 1.0 - (torch.exp(s_star - max_d) / (torch.sum(weights) + 1e-8))
            image_score = float((w_star * s_star).cpu().item())
        else:
            image_score = float(s_star.cpu().item())

        raw_grid = min_dists.reshape(H_f, W_f).cpu().numpy()
        dist_map = min_dists.reshape(1, 1, H_f, W_f)
        upsampled_map = F.interpolate(
            dist_map, size=original_size, mode="bilinear", align_corners=False
        ).squeeze(0).squeeze(0).cpu().numpy()

        if self.gaussian_sigma > 0:
            smoothed_map = gaussian_filter(upsampled_map, sigma=self.gaussian_sigma)
        else:
            smoothed_map = upsampled_map

        return image_score, smoothed_map, raw_grid

    @torch.no_grad()
    def predict_image(
        self,
        img_tensor: torch.Tensor,
        original_size: Tuple[int, int] = (224, 224),
        reweight: bool = True,
        b_neighbors: int = 9,
    ) -> Tuple[float, np.ndarray]:
        """Runs single-image inference returning (image_score, smoothed_map)."""
        image_score, smoothed_map, _ = self.predict_with_grid(
            img_tensor,
            original_size=original_size,
            reweight=reweight,
            b_neighbors=b_neighbors,
        )
        return image_score, smoothed_map
