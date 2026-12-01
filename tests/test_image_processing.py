import unittest
import cv2
import numpy as np
from src.image_processing import (
    detect_architectural_lines,
    draw_hough_edge_overlay,
    enhance_low_light_clahe,
    estimate_ambient_lighting,
)
from src.room import VirtualRoom


class TestDigitalImageProcessing(unittest.TestCase):
    def test_clahe_auto_triggers_on_dark_frame_and_skips_bright(self):
        dark = np.full((240, 320, 3), 28, dtype=np.uint8)
        dark[60:180, 80:240] = 52
        out_dark, applied_dark, luma_dark = enhance_low_light_clahe(dark)
        self.assertTrue(applied_dark)
        self.assertLess(luma_dark, 98.0)
        self.assertGreater(float(np.std(out_dark)), float(np.std(dark)))

        bright = np.full((240, 320, 3), 185, dtype=np.uint8)
        out_bright, applied_bright, luma_bright = enhance_low_light_clahe(bright)
        self.assertFalse(applied_bright)
        self.assertGreater(luma_bright, 150.0)
        self.assertTrue(np.array_equal(out_bright, bright))

    def test_ambient_lighting_estimation_responds_to_brightness_and_tint(self):
        dark_frame = np.full((180, 320, 3), 35, dtype=np.uint8)
        warm_bright = np.zeros((180, 320, 3), dtype=np.uint8)
        warm_bright[:, :] = (140, 185, 225)  # warm BGR

        g_dark, _, _ = estimate_ambient_lighting(dark_frame)
        g_warm, tint_warm, _ = estimate_ambient_lighting(warm_bright)
        self.assertLess(g_dark, g_warm)
        self.assertGreater(tint_warm[2], tint_warm[0])  # Red > Blue channel ratio

    def test_canny_hough_detects_synthetic_room_lines(self):
        img = np.full((360, 640, 3), 30, dtype=np.uint8)
        cv2.line(img, (80, 80), (560, 80), (220, 220, 220), 3)
        cv2.line(img, (80, 80), (80, 300), (220, 220, 220), 3)
        cv2.line(img, (80, 300), (560, 260), (220, 220, 220), 3)
        lines, ratio = detect_architectural_lines(img)
        self.assertGreater(len(lines), 0)
        self.assertGreater(ratio, 0.0)
        draw_hough_edge_overlay(img, lines)

    def test_ar_4_point_homography_roundtrip(self):
        room = VirtualRoom()
        quad = [(320, 360), (960, 360), (1120, 620), (160, 620)]
        room.set_ar_homography_quad(quad)
        self.assertIsNotNone(room._ar_H)

        for u, v in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.0, 0.0)]:
            sx, sy = room.room_uv_to_screen(u, v, top_down_mode=False, ar_camera_mode=True)
            u2, v2 = room.screen_to_room_uv(sx, sy, top_down_mode=False, ar_camera_mode=True)
            self.assertAlmostEqual(u, u2, places=3)
            self.assertAlmostEqual(v, v2, places=3)

        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        decorated = room.decorate_ar_camera_frame(dummy, show_stamp=True)
        self.assertEqual(decorated.shape, (720, 1280, 3))
        room.clear_ar_homography()
        self.assertIsNone(room._ar_H)


if __name__ == "__main__":
    unittest.main()
