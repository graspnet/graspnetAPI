import unittest

import numpy as np

from graspnetAPI import RectGrasp, RectGraspGroup
from graspnetAPI.utils.utils import batch_center_depth, center_depth


class CenterDepthTest(unittest.TestCase):
    def setUp(self):
        self.depths = np.full((3, 4), 1000, dtype=np.uint16)
        self.depths[1, 3] = 2000

    def test_negative_center_does_not_sample_the_opposite_edge(self):
        rect = RectGrasp(-1, 1, 0, 1, 2, 0.8, 7)
        self.assertIsNone(rect.to_grasp('kinect', self.depths))

    def test_batch_discards_only_out_of_frame_centers(self):
        rects = RectGraspGroup(np.array([
            [3, 1, 2, 1, 2, 0.9, 3],
            [-1, 1, 0, 1, 2, 0.8, 7],
            [1, 3, 2, 3, 2, 0.7, 8],
            [1, 1, 2, 1, 2, 0.6, 5],
        ]))
        grasps = rects.to_grasp_group('kinect', self.depths)
        np.testing.assert_array_equal(grasps.object_ids, [3, 5])
        np.testing.assert_allclose(grasps.translations[:, 2], [2.0, 1.0])
        self.assertIsNone(rects[1:3].to_grasp_group('kinect', self.depths))

    def test_bounds_are_checked_after_rounding(self):
        centers = np.array([[3.4, 1], [3.6, 1], [1, -0.6], [1, -0.4]])
        expected = [2000, 0, 0, 1000]
        samples = batch_center_depth(self.depths, centers, None, None)
        self.assertEqual(samples.dtype, self.depths.dtype)
        np.testing.assert_array_equal(samples, expected)
        for center, depth in zip(centers, expected):
            self.assertEqual(center_depth(self.depths, center, None, None), depth)
