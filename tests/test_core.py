"""Core unit tests for PatchCore modules, metrology metrics, and numerical invariants."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import MVTecDataset
from src.metrics import (
    compute_bayesian_cost_optimal_threshold,
    compute_image_metrics,
    compute_pixel_metrics,
    compute_pro_score,
    compute_unsupervised_quantile_threshold,
)
from src.models import ResNet50FeatureExtractor, SwinTransformerFeatureExtractor
from src.patchcore import PatchCore
from src.visualization import denormalize_image


class TestCorePipeline(unittest.TestCase):
    def test_pro_perfect_map_returns_one(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:16, 8:16] = 1
        amap = np.zeros((32, 32), dtype=np.float32)
        amap[8:16, 8:16] = 10.0
        pro = compute_pro_score([mask], [amap], max_fpr=0.3, num_thresholds=200)
        self.assertAlmostEqual(pro, 1.0, places=5)

    def test_single_class_metrics_return_nan(self):
        res_img = compute_image_metrics([0, 0, 0], [1.0, 2.0, 3.0])
        self.assertTrue(np.isnan(res_img["image_roc_auc"]))
        res_pix = compute_pixel_metrics([np.zeros((16, 16))], [np.ones((16, 16))])
        self.assertTrue(np.isnan(res_pix["pixel_roc_auc"]))

    def test_bayesian_risk_penalizes_escapes_under_factory_priors(self):
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([5.0, 8.0, 11.0, 10.5, 15.0, 18.0])
        _, _, details = compute_bayesian_cost_optimal_threshold(
            y_true, y_score, cost_fp=1.0, cost_fn=100.0, pi_0=0.98, pi_1=0.02
        )
        self.assertEqual(details["fn"], 0)

    def test_unsupervised_quantile_threshold(self):
        tau = compute_unsupervised_quantile_threshold([1.0, 2.0, 3.0, 4.0, 5.0], quantile=0.995)
        self.assertGreaterEqual(tau, 4.9)

    def test_frozen_backbones_stay_in_eval_and_output_expected_channels(self):
        x = torch.randn(1, 3, 224, 224)
        resnet = ResNet50FeatureExtractor()
        swin = SwinTransformerFeatureExtractor()
        resnet.train()
        swin.train()
        self.assertFalse(resnet.training)
        self.assertFalse(swin.training)
        with torch.no_grad():
            f_rn = resnet(x)
            f_sw = swin(x)
        self.assertEqual(tuple(f_rn.shape), (1, 1536, 28, 28))
        self.assertEqual(tuple(f_sw.shape), (1, 576, 28, 28))

    def test_sequential_minimax_covers_all_clusters(self):
        rng = torch.Generator().manual_seed(0)
        centers = torch.randn(20, 128, generator=rng) * 50.0
        pts = (centers.unsqueeze(1) + torch.randn(20, 50, 128, generator=rng) * 0.1).reshape(-1, 128)
        pc = PatchCore(ResNet50FeatureExtractor(), device="cpu")
        sub = pc._coreset_subsampling(pts, ratio=0.02, target_size=20, seed=42)
        max_radius = torch.cdist(pts, sub).min(dim=1).values.max().item()
        self.assertLess(max_radius, 3.0)

    def test_predict_rejects_batch_gt_one(self):
        pc = PatchCore(SwinTransformerFeatureExtractor(), device="cpu")
        pc.memory_bank = torch.randn(32, 576)
        with self.assertRaises(ValueError):
            pc.predict_image(torch.randn(2, 3, 224, 224))
        score, amap, raw_grid = pc.predict_with_grid(torch.randn(1, 3, 224, 224), original_size=(224, 224))
        self.assertIsInstance(score, float)
        self.assertEqual(amap.shape, (224, 224))
        self.assertEqual(raw_grid.shape, (28, 28))

    def test_sample_images_dataset_loads_and_denormalizes(self):
        ds = MVTecDataset("metal_nut", split="test", root_dir=str(PROJECT_ROOT / "data" / "sample_images"))
        self.assertGreaterEqual(len(ds), 3)
        img_t, _, mask_t, _, _ = ds[0]
        self.assertEqual(tuple(img_t.shape), (3, 224, 224))
        self.assertEqual(tuple(mask_t.shape), (1, 224, 224))
        rgb = denormalize_image(img_t)
        self.assertEqual(rgb.shape, (224, 224, 3))
        self.assertGreaterEqual(float(rgb.min()), 0.0)
        self.assertLessEqual(float(rgb.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
