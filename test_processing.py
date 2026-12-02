"""Run from this folder: python -m unittest -v test_processing.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from processing import Parameters, apply_operation, read_image, sample_image, write_image


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        self.image = sample_image()

    def test_operations_do_not_mutate_the_original(self):
        original = self.image.copy()
        operations = ('crop', 'resize', 'affine', 'gaussian', 'mosaic', 'feather',
                      'gray', 'threshold', 'erode', 'dilate', 'opening', 'closing', 'canny')
        for name in operations:
            with self.subTest(operation=name):
                output = apply_operation(self.image, name, roi=(50, 80, 300, 350))
                self.assertEqual(output.dtype, np.uint8)
                self.assertGreater(output.size, 0)
                np.testing.assert_array_equal(self.image, original)

    def test_crop_uses_original_pixel_coordinates(self):
        result = apply_operation(self.image, 'crop', roi=(11, 27, 84, 69))
        self.assertEqual(result.shape, (42, 73, 3))
        np.testing.assert_array_equal(result[0, 0], self.image[27, 11])
        np.testing.assert_array_equal(result[-1, -1], self.image[68, 83])
        with self.assertRaises(ValueError):
            apply_operation(self.image, 'crop', roi=(20, 20, 20, 40))

    def test_square_padding_keeps_aspect_ratio(self):
        image = np.full((20, 40, 3), 200, dtype=np.uint8)
        result = apply_operation(image, 'resize', Parameters(size=80))
        self.assertEqual(result.shape, (80, 80, 3))
        self.assertTrue(np.all(result[:40] == 200))
        self.assertTrue(np.all(result[40:] == 0))

    def test_zero_rotation_and_unit_scale_preserve_pixels(self):
        result = apply_operation(self.image, 'affine', Parameters(angle=0, scale=1))
        np.testing.assert_array_equal(result, self.image)

    def test_gaussian_and_mosaic_leave_pixels_outside_roi_unchanged(self):
        roi = (90, 100, 300, 320)
        outside = np.ones(self.image.shape[:2], dtype=bool)
        outside[100:320, 90:300] = False
        for name in ('gaussian', 'mosaic'):
            with self.subTest(operation=name):
                result = apply_operation(self.image, name, roi=roi)
                np.testing.assert_array_equal(result[outside], self.image[outside])
                self.assertTrue(np.any(result[~outside] != self.image[~outside]))

    def test_binary_algorithms_return_only_zero_or_255(self):
        for name in ('threshold', 'erode', 'dilate', 'opening', 'closing', 'canny'):
            with self.subTest(operation=name):
                result = apply_operation(self.image, name)
                self.assertEqual(result.ndim, 2)
                self.assertTrue(set(np.unique(result)).issubset({0, 255}))

    def test_erosion_shrinks_and_dilation_expands_white_foreground(self):
        image = np.zeros((31, 31, 3), dtype=np.uint8)
        image[10:21, 10:21] = 255
        params = Parameters(kernel=3)
        eroded = apply_operation(image, 'erode', params)
        dilated = apply_operation(image, 'dilate', params)
        self.assertLess(np.count_nonzero(eroded), 11 * 11)
        self.assertGreater(np.count_nonzero(dilated), 11 * 11)

    def test_opening_removes_isolated_speckle_and_closing_fills_hole(self):
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        image[10:30, 10:30] = 255
        image[20, 20] = 0
        image[4, 4] = 255
        params = Parameters(kernel=3)
        opened = apply_operation(image, 'opening', params)
        closed = apply_operation(image, 'closing', params)
        self.assertEqual(opened[4, 4], 0)
        self.assertEqual(opened[15, 15], 255)
        self.assertEqual(closed[20, 20], 255)

    def test_inverted_threshold_is_the_complement(self):
        normal = apply_operation(self.image, 'threshold')
        inverted = apply_operation(self.image, 'threshold', Parameters(invert=True))
        np.testing.assert_array_equal(inverted, 255 - normal)

    def test_rejects_reversed_canny_thresholds(self):
        with self.assertRaises(ValueError):
            apply_operation(self.image, 'canny', Parameters(low=180, high=50))

    def test_unicode_image_path_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ảnh kết quả.png'
            write_image(path, self.image)
            np.testing.assert_array_equal(read_image(path), self.image)


if __name__ == '__main__':
    unittest.main()
