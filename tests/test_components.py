import unittest

import numpy as np
import torch
from PIL import Image

from src.losses import ArcFace, contrastive
from src.metrics import calibration_threshold, evaluate, occlusion_knee
from src.model import CBAM, ECA, SE, FaceEncoder
from src.occlusion import face_region, synthesize


class ComponentTests(unittest.TestCase):
    def test_attention_shapes_and_gradients(self):
        for module in (SE, ECA, CBAM):
            sample = torch.randn(2, 64, 8, 8, requires_grad=True)
            result = module(64)(sample)
            self.assertEqual(result.shape, sample.shape)
            result.mean().backward()
            self.assertTrue(torch.isfinite(sample.grad).all())

    def test_embedding_and_joint_loss(self):
        model = FaceEncoder("resnet18", "eca", 512)
        ids = torch.tensor([0, 1])
        clean = model(torch.randn(2, 3, 64, 64))
        masked = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(clean.shape, (2, 512))
        metric, positives, negatives = contrastive(clean, masked, ids, ids, 1.0)
        self.assertEqual((int(positives), int(negatives)), (2, 2))
        loss = ArcFace(512, 2, .5, 64)(masked, ids) + .5 * metric
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_calibrated_verification(self):
        threshold = calibration_threshold([.9, .7, .2, .1], [1, 1, 0, 0], .001)
        self.assertAlmostEqual(threshold, .7)
        results = evaluate([.85, .65, .6, .1], [1, 1, 0, 0], threshold, .001)
        self.assertAlmostEqual(results["accuracy"], .75)
        self.assertAlmostEqual(results["tar_at_calibrated_threshold"], .5)
        self.assertAlmostEqual(results["eer"], 0)
        self.assertTrue(np.isfinite(list(results.values())).all())


    def test_coverage_on_geometric_fixture(self):
        points = np.full((68, 2), 56.0)
        theta = np.linspace(np.pi, 0, 17)
        points[:17] = np.column_stack((56 + 40*np.cos(theta), 52 + 45*np.sin(theta)))
        points[17:27] = np.column_stack((np.linspace(17, 95, 10), np.full(10, 39)))
        points[27] = [56, 49]
        points[30] = [56, 69]
        image = Image.new("RGB", (112, 112), (255, 255, 255))
        region = face_region(points, image.size)
        for template in ("surgical", "n95", "cloth"):
            for target in (0, .20, .35, .50, .65, .80):
                output, actual, passed = synthesize(image, points, target, template)
                changed = (np.asarray(output) != 255).any(axis=-1)
                self.assertTrue(passed)
                self.assertFalse(changed[~region].any())
                self.assertAlmostEqual(changed.sum()/region.sum(), actual)

    def test_operational_knee(self):
        ratios = [0, .20, .35, .50, .65, .80]
        result = occlusion_knee(ratios, [.98, .95, .93, .85, .79, .60])
        self.assertEqual(result["observed_threshold"], [.65, .79])
        self.assertIsNone(occlusion_knee(ratios, [.88, .85, .83, .79, .75, .68])["observed_threshold"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
