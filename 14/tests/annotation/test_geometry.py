from copy import deepcopy
from unittest import TestCase

from training.annotation.geometry import axis_aligned_rectangle, rectangle_corners
from training.annotation.workflow import WorkflowError


def rectangle(x, y, width, height, angle, image_size=(200, 100)):
    return {
        "id": "region", "from_name": "field", "type": "rectanglelabels", "to_name": "image",
        "image_rotation": 0, "original_width": image_size[0], "original_height": image_size[1],
        "value": {"x": x, "y": y, "width": width, "height": height,
                  "rotation": angle, "rectanglelabels": ["doc_date"]},
    }


class RectangleGeometryTests(TestCase):
    def assert_points_almost_equal(self, actual, expected):
        for point, expected_point in zip(actual, expected, strict=True):
            for coordinate, expected_coordinate in zip(point, expected_point, strict=True):
                self.assertAlmostEqual(coordinate, expected_coordinate)

    def test_zero_angle_preserves_geometry_and_scales_percentages(self):
        result = rectangle(10, 20, 30, 40, 0)
        self.assert_points_almost_equal(rectangle_corners(result, 200, 100),
                                        ((20, 20), (80, 20), (80, 60), (20, 60)))
        self.assertEqual(axis_aligned_rectangle(result, 200, 100), result)

    def test_positive_angle_rotates_clockwise_in_image_pixels(self):
        result = rectangle(30, 20, 20, 10, 90)
        self.assert_points_almost_equal(rectangle_corners(result, 200, 100),
                                        ((60, 20), (60, 60), (50, 60), (50, 20)))
        aligned = axis_aligned_rectangle(result, 200, 100)
        self.assert_points_almost_equal(rectangle_corners(aligned, 200, 100),
                                        ((50, 20), (60, 20), (60, 60), (50, 60)))

    def test_negative_angle_uses_top_left_anchor_on_portrait_image(self):
        result = rectangle(20, 60, 30, 10, -90, (100, 300))
        self.assert_points_almost_equal(rectangle_corners(result, 100, 300),
                                        ((20, 180), (20, 150), (50, 150), (50, 180)))
        aligned = axis_aligned_rectangle(result, 100, 300)
        self.assert_points_almost_equal(rectangle_corners(aligned, 100, 300),
                                        ((20, 150), (50, 150), (50, 180), (20, 180)))

    def test_small_angle_expands_just_enough_to_contain_every_corner(self):
        for angle in (-12, 12):
            with self.subTest(angle=angle):
                dimensions = (3435, 2409)
                result = rectangle(71, 66, 13, 4, angle, dimensions)
                xs, ys = zip(*rectangle_corners(result, *dimensions))
                aligned = axis_aligned_rectangle(result, *dimensions)
                top_left, _, bottom_right, _ = rectangle_corners(aligned, *dimensions)
                self.assert_points_almost_equal((top_left, bottom_right),
                                                ((min(xs), min(ys)), (max(xs), max(ys))))
                self.assertEqual(aligned["value"]["rotation"], 0)

    def test_boundary_box_is_kept_and_outside_box_is_rejected(self):
        inside = rectangle(20, 40, 30, 40, 90)
        aligned = axis_aligned_rectangle(inside, 200, 100)
        self.assert_points_almost_equal(rectangle_corners(aligned, 200, 100),
                                        ((0, 40), (40, 40), (40, 100), (0, 100)))
        with self.assertRaises(WorkflowError):
            axis_aligned_rectangle(rectangle(20, 60, 30, 40, 90), 200, 100)

    def test_dimensions_and_image_rotation_are_validated(self):
        result = rectangle(20, 40, 30, 40, 1)
        with self.assertRaises(WorkflowError):
            axis_aligned_rectangle(result, 100, 200)
        result["image_rotation"] = 90
        with self.assertRaises(WorkflowError):
            axis_aligned_rectangle(result, 200, 100)

    def test_result_attributes_and_original_are_preserved(self):
        result = rectangle(20, 40, 30, 40, 1)
        result["value"]["field_state"] = "filled"
        result["value"]["text_type"] = "printed"
        result["value"]["transcription"] = "sample"
        original = deepcopy(result)
        aligned = axis_aligned_rectangle(result, 200, 100)
        self.assertEqual(result, original)
        self.assertEqual({k: v for k, v in aligned.items() if k != "value"},
                         {k: v for k, v in original.items() if k != "value"})
        for key in ("rectanglelabels", "field_state", "text_type", "transcription"):
            self.assertEqual(aligned["value"][key], original["value"][key])
