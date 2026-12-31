from unittest import TestCase

import numpy as np

from native.kernels import roots, sample_layers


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

    def test_layer_sampling(self):
        z, y, x = np.indices((9, 8, 7))
        volume = (10*z + 7*y + 3*x).astype(np.uint8)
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

    def test_sampling_validation(self):
        volume = np.ones((2, 2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            sample_layers(volume, [[0., 0.]], [[0., 0.]], [0.])
        with self.assertRaises(ValueError):
            sample_layers(volume, [[0., 0., 0.]], [[0., 0., 0.]], [0.], limit=(2, 1, 2))
