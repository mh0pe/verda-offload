from unittest import TestCase

import numpy as np

from native.kernels import cell_keys, nearest_neighbors, roots, sample_layers


class Kernels(TestCase):
    def test_turn_offsets(self):
        parent = [0, 0, 1, 3, 2]
        np.testing.assert_array_equal(roots(parent, [0, -3, 2, 0, 4]),
                                      [[0, 0, 0, 3, 0], [0, -3, -1, 0, 3]])
        self.assertEqual(roots([], [])[0].size, 0)
        with self.assertRaises(ValueError):
            roots([1, 0], [0, 0])
        with self.assertRaises(ValueError):
            roots([0, 6], [0, 0])

    def test_cell_keys_and_nearest_neighbors(self):
        rng = np.random.default_rng(13)
        for dtype in (np.float32, np.float64):
            pts = rng.uniform(0.0, 40.0, size=(250, 3)).astype(dtype)
            q = rng.uniform(0.0, 42.0, size=(120, 3)).astype(dtype)
            keys = cell_keys(pts)
            # Check key matches Python floor-div by 8 packing.
            for i in (0, 17, 249):
                iz, iy, ix = (int(pts[i, c]) // 8 for c in range(3))
                self.assertEqual(int(keys[i]), (iz << 40) | (iy << 20) | ix)
            got = nearest_neighbors(q, pts, reach=5.5)
            d = np.linalg.norm(q[:, None, :].astype(np.float64) - pts[None, :, :].astype(np.float64), axis=2)
            idx = d.argmin(axis=1)
            expected = np.where(d[np.arange(len(q)), idx] <= 5.5, idx, -1)
            np.testing.assert_array_equal(got, expected)
        self.assertEqual(cell_keys(np.empty((0, 3))).size, 0)
        np.testing.assert_array_equal(nearest_neighbors([[0, 0, 0]], np.empty((0, 3))), [-1])
        with self.assertRaises(ValueError):
            nearest_neighbors([[0, 0, 0]], [[1, 1, 1]], sorted_keys=[0])
        with self.assertRaises(ValueError):
            nearest_neighbors([[0, 0, 0]], [[1, 1, 1]], reach=-1.0)

    def test_layer_sampling(self):
        z, y, x = np.indices((9, 8, 7))
        volume = (10 * z + 7 * y + 3 * x).astype(np.uint8)
        generator = np.random.default_rng(7)
        points = generator.uniform(2, 4, size=(300, 3))
        normals = generator.uniform(-.4, .4, size=(300, 3))
        depths = np.linspace(-2., 2., 70)
        for n in (3, len(depths)):
            d = depths[:n]
            xyz = points[None, :, :] + d[:, None, None] * normals[None, :, :]
            expected = np.floor(xyz @ np.array([10., 7., 3.]) + .5).astype(np.uint8)
            np.testing.assert_array_equal(sample_layers(volume, points, normals, d), expected)
        invalid = np.array([[np.nan, 0., 0.], [-1., 1., 1.], [8., 1., 1.]])
        np.testing.assert_array_equal(sample_layers(volume, invalid, np.zeros_like(invalid), [0]),
                                      np.zeros((1, 3), np.uint8))
        # Boundary fallback uses missing-corner zero-fill (0.8 * volume[8,1,1] = 72) when enabled.
        edge = np.array([[8.2, 1.0, 1.0]])
        self.assertEqual(sample_layers(volume, edge, [[0., 0., 0.]], [0])[0, 0], 0)
        self.assertEqual(
            sample_layers(volume, edge, [[0., 0., 0.]], [0], allow_partial_boundary=True)[0, 0],
            int(0.8 * int(volume[8, 1, 1]) + 0.5),
        )

    def test_sampling_validation(self):
        volume = np.ones((2, 2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            sample_layers(volume, [[0., 0.]], [[0., 0.]], [0.])
        with self.assertRaises(ValueError):
            sample_layers(volume, [[0., 0., 0.]], [[0., 0., 0.]], [0.], limit=(2, 1, 2))
