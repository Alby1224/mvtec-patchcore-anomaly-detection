import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from typing import Optional, Tuple


class PatchCore:
    """
    PatchCore Engine for Unsupervised Anomaly Detection & Defect Localization.
    Supports arbitrary PyTorch backbones, greedy minimax coreset subsampling,
    and continuous pixel-level anomaly heatmap rendering.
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

        for imgs, labels, _, _, _ in train_loader:
            imgs = imgs.to(self.device)
            feats = self.backbone(imgs)
            B, C, H, W = feats.shape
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

    def _coreset_subsampling(self, features: torch.Tensor, ratio: float) -> torch.Tensor:
        """
        Greedy k-Center Minimax Selection with Random Orthogonal Projection
        for sub-quadratic coreset reduction.
        """
        N, D = features.shape
        target_size = max(1, int(N * ratio))

        proj_dim = min(128, D)
        np.random.seed(42)
        torch.manual_seed(42)
        proj_matrix = torch.randn(D, proj_dim) / np.sqrt(proj_dim)
        features_proj = torch.matmul(features, proj_matrix)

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
    def predict_image(
        self,
        img_tensor: torch.Tensor,
        original_size: Tuple[int, int] = (224, 224),
        reweight: bool = True,
        b_neighbors: int = 9,
    ) -> Tuple[float, np.ndarray]:
        """
        Runs single-image inference.
        Returns:
          - image_score: maximal patch deviation from nominal memory bank (with optional softmax reweighting)
          - anomaly_map: continuous 2D heatmap convolved with isotropic Gaussian filter
        """
        self.backbone.eval()
        if self.memory_bank is None:
            raise ValueError("Memory bank not initialized. Call fit() before predict.")

        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        img_tensor = img_tensor.to(self.device)

        feats = self.backbone(img_tensor)
        _, C, H_f, W_f = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(-1, C)

        dist_matrix = torch.cdist(patches, self.memory_bank, p=2)
        min_dists, _ = torch.min(dist_matrix, dim=1)
        s_star, max_patch_idx = torch.max(min_dists, dim=0)

        # Roth et al. (2022) Eq. 6 & 7: Neighborhood Softmax Reweighting
        if reweight and self.memory_bank.shape[0] > 1:
            p_star_dists = dist_matrix[max_patch_idx]
            b = min(b_neighbors, self.memory_bank.shape[0])
            top_b_dists, _ = torch.topk(p_star_dists, k=b, largest=False)
            max_d = torch.max(top_b_dists)
            weights = torch.exp(top_b_dists - max_d)
            w_star = 1.0 - (torch.exp(s_star - max_d) / (torch.sum(weights) + 1e-8))
            image_score = float((w_star * s_star).cpu().item())
        else:
            image_score = float(s_star.cpu().item())

        dist_map = min_dists.reshape(1, 1, H_f, W_f)
        upsampled_map = F.interpolate(
            dist_map, size=original_size, mode="bilinear", align_corners=False
        ).squeeze().cpu().numpy()

        if self.gaussian_sigma > 0:
            smoothed_map = gaussian_filter(upsampled_map, sigma=self.gaussian_sigma)
        else:
            smoothed_map = upsampled_map

        return image_score, smoothed_map
