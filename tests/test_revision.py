import unittest

import numpy as np
import torch

from scripts.evaluate_all import pairs
from src.metrics import cosine_rows
from src.reconstruction import ssim


class RevisionTests(unittest.TestCase):
    def test_near_collinear_scores_keep_order(self):
        ref = np.array([[1, 0], [1, 0]], dtype=np.float32)
        probe = np.array([[1, 0.00001], [1, 0.00002]], dtype=np.float32)
        scores = pairs(ref, probe, np.array([0, 1]), np.array([0, 1]))
        self.assertGreater(scores[0], scores[1])
        self.assertLess(scores[0], 1.0)
        np.testing.assert_allclose(scores, cosine_rows(ref, probe), rtol=0, atol=1e-15)

    def test_ssim_scales_and_pairs(self):
        x = torch.zeros(2, 3, 12, 12)
        y = x.clone()
        y[1] = 1
        result = ssim(x, y)
        self.assertAlmostEqual(result[0].item(), 1.0, places=5)
        self.assertAlmostEqual(result[1].item(), 0.0001 / 1.0001, places=7)


if __name__ == "__main__":
    unittest.main()
