import os
from typing import List, Dict, Optional, Union
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def denormalize_image(img_tensor_or_np: Union[np.ndarray, "torch.Tensor"]) -> np.ndarray:
    """
    Inverts ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    returning RGB array values clipped in [0, 1].
    Handles PyTorch tensors (CPU/CUDA), 2D, 3D (CHW / HWC), and 4D single-batch inputs.
    """
    if hasattr(img_tensor_or_np, "detach"):
        img = img_tensor_or_np.detach().cpu().numpy()
    elif hasattr(img_tensor_or_np, "numpy"):
        img = img_tensor_or_np.numpy()
    else:
        img = np.asarray(img_tensor_or_np, dtype=np.float32)

    # Squeeze single-image batch dimension (1, C, H, W) -> (C, H, W)
    if img.ndim == 4:
        if img.shape[0] != 1:
            raise ValueError(f"Expected single-image batch (1, C, H, W), got {img.shape}")
        img = img[0]

    # Handle 2D grayscale image (H, W) -> (H, W, 1)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]

    # Convert Channels-First (C, H, W) to Channels-Last (H, W, C)
    if img.ndim == 3 and img.shape[0] in [1, 3] and (img.shape[0] != img.shape[2] or img.shape[0] < img.shape[1]):
        img = np.transpose(img, (1, 2, 0))

    # Expand single channel to 3 channels for RGB ImageNet statistics
    if img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    img = std * img + mean
    return np.clip(img, 0.0, 1.0)


def plot_anomaly_sample(
    img_tensor: Union[np.ndarray, "torch.Tensor"],
    gt_mask: Union[np.ndarray, "torch.Tensor"],
    anomaly_map: Union[np.ndarray, "torch.Tensor"],
    title: str = "Inspection",
    save_path: Optional[str] = None,
    show: bool = False,
):
    """
    Renders 4-panel diagnostic inspection view:
    1. Input RGB Image
    2. Ground-Truth Defect Mask
    3. Predicted Anomaly Heatmap
    4. Defect Localization Overlay
    """
    rgb_img = denormalize_image(img_tensor)

    if hasattr(gt_mask, "detach"):
        gt_arr = gt_mask.detach().cpu().numpy()
    else:
        gt_arr = np.asarray(gt_mask)
    gt_arr = np.squeeze(gt_arr)

    if hasattr(anomaly_map, "detach"):
        amap_arr = anomaly_map.detach().cpu().numpy()
    else:
        amap_arr = np.asarray(anomaly_map)
    amap_arr = np.squeeze(amap_arr)

    amap_min = float(amap_arr.min())
    amap_max = float(amap_arr.max())
    amap_norm = (amap_arr - amap_min) / (amap_max - amap_min + 1e-8)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    axes[0].imshow(rgb_img)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(gt_arr, cmap="gray")
    axes[1].set_title("Ground-Truth Mask")
    axes[1].axis("off")

    im = axes[2].imshow(amap_norm, cmap="jet", vmin=0.0, vmax=1.0)
    axes[2].set_title(f"Anomaly Heatmap\n(Min-Max Scaled [{amap_min:.2f}, {amap_max:.2f}])")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(rgb_img)
    axes[3].imshow(amap_norm, cmap="jet", alpha=0.45)
    axes[3].set_title("Defect Localization Overlay")
    axes[3].axis("off")

    fig.suptitle(title, y=0.98, fontsize=13, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)


def plot_benchmark_barplots(
    df_results, save_path: Optional[str] = None, show: bool = False
):
    """
    Renders comparative barplots for ResNet-50 vs Swin-T across categories.
    Ensures non-overlapping labels, clean legends, and dynamic scaling.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    min_img = float(df_results["Image ROC-AUC (%)"].min())
    min_pix = float(df_results["Pixel ROC-AUC (%)"].min())

    # Dynamic scaling: anchor at 80% if performance is high, or scale down safely to include lower values
    y_min_img = max(0.0, min(80.0, min_img - 4.0))
    y_min_pix = max(0.0, min(80.0, min_pix - 4.0))

    n_models = df_results["Model"].nunique() if "Model" in df_results.columns else 2
    if n_models <= 2:
        palette = ["#2b5c8f", "#d95f02"][:n_models]
    else:
        palette = sns.color_palette("tab10", n_colors=n_models)

    # 1. Image-Level Detection
    sns.barplot(
        data=df_results,
        x="Category",
        y="Image ROC-AUC (%)",
        hue="Model",
        palette=palette,
        ax=axes[0]
    )
    axes[0].set_title("Image-Level Detection ROC-AUC (%)", pad=12, weight="bold")
    axes[0].set_ylim(y_min_img, 102.5)
    axes[0].set_xlabel("Industrial Category", labelpad=8)
    axes[0].set_ylabel("ROC-AUC (%)", labelpad=8)
    axes[0].legend(title="Backbone Architecture", loc="lower right")

    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)

    # 2. Pixel-Level Localization
    sns.barplot(
        data=df_results,
        x="Category",
        y="Pixel ROC-AUC (%)",
        hue="Model",
        palette=palette,
        ax=axes[1]
    )
    axes[1].set_title("Pixel-Level Localization ROC-AUC (%)", pad=12, weight="bold")
    axes[1].set_ylim(y_min_pix, 102.5)
    axes[1].set_xlabel("Industrial Category", labelpad=8)
    axes[1].set_ylabel("ROC-AUC (%)", labelpad=8)
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()

    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)

    fig.suptitle("Comparative Evaluation: ResNet-50 vs. Swin-T under PatchCore", y=0.99, fontsize=14, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if save_path:
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)
