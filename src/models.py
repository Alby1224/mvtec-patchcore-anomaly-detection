import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ResNet50FeatureExtractor(nn.Module):
    """
    Convolutional Feature Extractor using intermediate stages of ResNet-50.
    Extracts dense multi-scale spatial representations from layer2 and layer3,
    aligned via bilinear interpolation and concatenated into 1536-dimensional patch embeddings.
    """
    def __init__(self, pool_kernel_size: int = 3):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        resnet.eval()

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3

        # Freeze all backbone weights (non-parametric feature extraction)
        for param in self.parameters():
            param.requires_grad = False

        self.pool = nn.AvgPool2d(kernel_size=pool_kernel_size, stride=1, padding=pool_kernel_size // 2)

    def train(self, mode: bool = True):
        """Keep frozen backbone and BatchNorm running statistics permanently in eval mode."""
        return super().train(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, 3, H, W)
        Output: Patch embeddings (B, 1536, H_feat, W_feat) -> e.g. (B, 1536, 28, 28)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        feat_l2 = self.layer2(x)  # (B, 512, 28, 28)
        feat_l3 = self.layer3(feat_l2)  # (B, 1024, 14, 14)

        # Local spatial neighborhood aggregation
        feat_l2 = self.pool(feat_l2)
        feat_l3 = self.pool(feat_l3)

        # Bilinear interpolation of deeper layer to match spatial resolution
        feat_l3_resized = F.interpolate(
            feat_l3, size=feat_l2.shape[-2:], mode="bilinear", align_corners=False
        )

        # Channel concatenation (512 + 1024 = 1536)
        features = torch.cat([feat_l2, feat_l3_resized], dim=1)
        return features


class SwinTransformerFeatureExtractor(nn.Module):
    """
    Hierarchical Vision Transformer Extractor using Swin-T shifted-window self-attention blocks.
    Captures dense visual tokens integrating local micro-texture and long-range geometric context.
    """
    def __init__(self, pool_kernel_size: int = 3):
        super().__init__()
        swin = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        swin.eval()

        self.features = swin.features
        for param in self.parameters():
            param.requires_grad = False

        self.pool = nn.AvgPool2d(kernel_size=pool_kernel_size, stride=1, padding=pool_kernel_size // 2)

    def train(self, mode: bool = True):
        """Keep frozen backbone and BatchNorm running statistics permanently in eval mode."""
        return super().train(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, 3, 224, 224)
        Output: Patch embeddings (B, 576, 28, 28)
        """
        x = self.features[0](x)
        x = self.features[1](x)
        x = self.features[2](x)
        feat_stage1 = self.features[3](x)  # (B, 28, 28, 192)

        x = self.features[4](feat_stage1)
        feat_stage2 = self.features[5](x)  # (B, 14, 14, 384)

        # Permute from (B, H, W, C) to (B, C, H, W)
        feat_stage1 = feat_stage1.permute(0, 3, 1, 2)
        feat_stage2 = feat_stage2.permute(0, 3, 1, 2)

        feat_stage1 = self.pool(feat_stage1)
        feat_stage2 = self.pool(feat_stage2)

        feat_stage2_resized = F.interpolate(
            feat_stage2, size=feat_stage1.shape[-2:], mode="bilinear", align_corners=False
        )

        # Concatenation of hierarchical tokens (192 + 384 = 576 channels)
        features = torch.cat([feat_stage1, feat_stage2_resized], dim=1)
        return features
