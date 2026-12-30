"""Regression test for collapsed triangles and disconnected skinning vertices."""
import unittest

import numpy as np

from src.utils import inpaint


class WeightTests(unittest.TestCase):
    def test_degenerate_face_does_not_disable_interpolation(self):
        vertices = np.array([[0.,0,0], [1.,0,0], [1.,1,0], [0.,1,0],
                             [.5,.5,0], [0.,0,0]])
        faces = np.array([[0,1,4], [1,2,4], [2,3,4], [3,0,4], [0,5,1]])
        weights = np.array([[1.,0], [0.,1], [0.,1], [1.,0], [0.,0], [0.,0]])
        matched = np.array([True, True, True, True, False, False])
        for scale in (1., 1000.):
            result, ok, info = inpaint(vertices * scale, faces, weights, matched, return_info=True)
            self.assertTrue(ok)
            self.assertEqual(info["inpaint_method"], "min_quad_with_fixed")
            self.assertEqual(info["excluded_faces"], 1)
            np.testing.assert_allclose(result[:4], weights[:4])
            np.testing.assert_allclose(result[4], [.5,.5], atol=1e-5)
            np.testing.assert_allclose(result[5], [1.,0])
            np.testing.assert_allclose(result.sum(1), 1.)


if __name__ == "__main__":
    unittest.main()
