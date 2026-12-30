import unittest

import numpy as np

from semantic_uv import ArmRepair, refine_uv


def example():
    # Two detached arms, each with an upper arm, forearm and hand. The right
    # arm's two distal segments incorrectly index the left side of the atlas.
    vertex = np.array([[.2, 0, 0], [.5, 0, 0], [.8, 0, 0],
                       [-.2, 0, 0], [-.5, 0, 0], [-.8, 0, 0]])
    joints = np.array([16, 18, 20, 17, 19, 21])
    colors = np.array([[10, 20], [40, 20], [70, 20], [100, 20], [130, 20], [160, 20]])
    model = ArmRepair(vertex, joints, colors / 255.0)
    rgba = np.full((241, 4), 255, np.uint8)
    rgba[:240, :2] = colors[np.repeat([0, 1, 2, 3, 1, 2], 40)]
    rgba[240, :2] = colors[1]  # isolated false arm label
    tri = np.arange(118)[:, None] + np.arange(3)[None, :]
    faces = np.vstack((tri, tri + 120)).astype("<u4")
    return model, rgba, faces


class RepairTests(unittest.TestCase):
    def test_distal_patch_and_masks(self):
        model, rgba, faces = example()
        before = rgba.copy()
        report, masks = model.apply(rgba, faces)
        self.assertEqual(report["changed"], 80)
        np.testing.assert_array_equal(rgba[:160], before[:160])
        np.testing.assert_array_equal(rgba[160:240, 0], np.repeat([130, 160], 40))
        np.testing.assert_array_equal(rgba[:, 2:], before[:, 2:])
        self.assertEqual(masks["trusted"].sum(), 160)
        self.assertTrue(masks["isolated"][-1])
        self.assertFalse((masks["isolated"] & masks["trusted"]).any())
        second, masks = model.apply(rgba, faces)
        self.assertEqual(second["changed"], 0)
        self.assertIsNone(masks)

    def test_uncertain_upper_arm(self):
        model, rgba, faces = example()
        rgba[120:140] = rgba[0]
        before = rgba.copy()
        report, masks = model.apply(rgba, faces)
        self.assertEqual(report["changed"], 0)
        self.assertIsNone(masks)
        np.testing.assert_array_equal(rgba, before)

    def test_joined_arms_are_skipped(self):
        model, rgba, faces = example()
        joined = np.vstack([faces, [119, 120, 121]])
        self.assertEqual(model.apply(rgba, joined)[0]["changed"], 0)

    def test_fitting_and_rigging_use_the_same_uv(self):
        engine, colors, faces = example()
        vertices = np.arange(len(colors) * 3).reshape(-1, 3) / 100
        original = np.round(colors[:, :2] / 255.0, 6)
        corrected, masks, patch = refine_uv(engine, vertices, faces, original)
        self.assertEqual(len(patch["indices"]), 80)
        self.assertTrue(masks["isolated"][-1])
        self.assertFalse(np.array_equal(original, corrected))
        applied = original.copy()
        applied[patch["indices"]] = patch["values"] / 255.0
        np.testing.assert_allclose(applied, corrected, atol=1e-6)
        again, masks, patch = refine_uv(engine, vertices, faces, corrected)
        self.assertIs(again, corrected)
        self.assertIsNone(masks)
        self.assertIsNone(patch)


if __name__ == "__main__":
    unittest.main()
