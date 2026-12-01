import unittest
import numpy as np
from src.room import VirtualRoom
from src.furniture import FurnitureItem
import os


MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "models"))


class TestVirtualRoom(unittest.TestCase):
    def test_bijective_3d_2d_ar_uv_roundtrip(self):
        room = VirtualRoom()
        for angle_idx in range(4):
            room.view_angle_idx = angle_idx
            for top_down in (False, True):
                for ar_mode in (False, True) if not top_down else (False,):
                    for u, v in [(0.0, 0.0), (-0.35, 0.25), (0.30, -0.40)]:
                        sx, sy = room.room_uv_to_screen(u, v, top_down_mode=top_down, ar_camera_mode=ar_mode)
                        u2, v2 = room.screen_to_room_uv(sx, sy, top_down_mode=top_down, ar_camera_mode=ar_mode)
                        self.assertAlmostEqual(u, u2, places=3)
                        self.assertAlmostEqual(v, v2, places=3)

    def test_clamp_position_respects_boundaries(self):
        room = VirtualRoom()
        for top_down in (False, True):
            cx, cy = room.clamp_position(-5000, -5000, top_down_mode=top_down)
            u, v = room.screen_to_room_uv(cx, cy, top_down_mode=top_down)
            self.assertGreaterEqual(u, -0.50)
            self.assertLessEqual(u, 0.50)
            self.assertGreaterEqual(v, -0.50)
            self.assertLessEqual(v, 0.50)

    def test_convert_scene_positions_preserves_floor_uv(self):
        room = VirtualRoom()
        chair = FurnitureItem("Modern Berjer", os.path.join(MODELS_DIR, "chairModernCushion.obj"), initial_pos=(580, 460), initial_scale=135.0)
        off_3d = chair.get_ground_offset_y(top_down_mode=False)
        u0, v0 = room.screen_to_room_uv(chair.pos[0], chair.pos[1] + off_3d, top_down_mode=False)

        room.convert_scene_positions([chair], from_top_down=False, to_top_down=True)
        u_2d, v_2d = room.screen_to_room_uv(chair.pos[0], chair.pos[1], top_down_mode=True)
        self.assertAlmostEqual(u0, u_2d, places=2)
        self.assertAlmostEqual(v0, v_2d, places=2)

        room.convert_scene_positions([chair], from_top_down=True, to_top_down=False)
        u_back, v_back = room.screen_to_room_uv(chair.pos[0], chair.pos[1] + off_3d, top_down_mode=False)
        self.assertAlmostEqual(u0, u_back, places=2)
        self.assertAlmostEqual(v0, v_back, places=2)

    def test_screen_to_wall_mount_covers_both_back_walls(self):
        room = VirtualRoom()
        for idx in range(4):
            room.view_angle_idx = idx
            room.invalidate_cache()
            _, _, elev_l, rot_l, _, _, _, h_l = room.screen_to_wall_mount(460, 290, item_scale=80.0)
            _, _, elev_r, rot_r, _, _, _, h_r = room.screen_to_wall_mount(820, 290, item_scale=80.0)
            self.assertGreater(elev_l, 20.0)
            self.assertGreater(elev_r, 20.0)
            self.assertGreater(h_l, 0)
            self.assertGreater(h_r, 0)
            self.assertNotEqual(rot_l, rot_r)

    def test_canvases_and_ar_overlay(self):
        room = VirtualRoom()
        studio = room.get_studio_canvas(1280, 720)
        bp = room.get_blueprint_canvas(1280, 720)
        self.assertEqual(studio.shape, (720, 1280, 3))
        self.assertEqual(bp.shape, (720, 1280, 3))

        raw = np.zeros((720, 1280, 3), dtype=np.uint8)
        ar_stamped = room.decorate_ar_camera_frame(raw, show_stamp=True)
        ar_clean = room.decorate_ar_camera_frame(raw, show_stamp=False)
        self.assertEqual(ar_stamped.shape, (720, 1280, 3))
        self.assertEqual(ar_clean.shape, (720, 1280, 3))
        self.assertFalse(np.array_equal(ar_stamped, ar_clean))

    def test_metric_calibration_and_door_window_obstructions(self):
        room = VirtualRoom()
        # Verify metric invariance across room sizes when scaling by px_per_meter
        sofa = FurnitureItem("Kanepe", os.path.join(MODELS_DIR, "loungeDesignSofa.obj"), initial_pos=(640, 440), initial_scale=155.0)
        w0, d0, h0 = sofa.get_metric_dimensions_cm(room)
        old_ppm = room.get_px_per_meter()
        room.cycle_size()
        sofa.scale *= room.get_px_per_meter() / old_ppm
        w1, d1, h1 = sofa.get_metric_dimensions_cm(room)
        self.assertAlmostEqual(w0, w1, delta=2)
        self.assertAlmostEqual(d0, d1, delta=2)
        self.assertAlmostEqual(h0, h1, delta=2)

        # Reset to Standart room and test Door obstruction
        room = VirtualRoom(size_idx=0)
        door = room.get_door_uv_zone()
        dx_p, dy_p = room.room_uv_to_screen(0.5 * (door["u_min"] + door["u_max"]), 0.5 * (door["v_min"] + door["v_max"]))
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        self.assertEqual(room.check_item_architectural_obstruction(wardrobe), "KAPI ÖNÜ ENGELLİ!")

        # Test Window obstruction: tall wardrobe blocks window, low sofa does not
        win = room.get_window_uv_zone()
        wx_p, wy_p = room.room_uv_to_screen(0.5 * (win["u_min"] + win["u_max"]), 0.5 * (win["v_min"] + win["v_max"]))
        wardrobe.pos[0] = wx_p
        wardrobe.pos[1] = wy_p - wardrobe.get_ground_offset_y()
        self.assertEqual(room.check_item_architectural_obstruction(wardrobe), "PENCERE ÖNÜ ENGELLİ!")

        low_sofa = FurnitureItem("Kanepe", os.path.join(MODELS_DIR, "loungeDesignSofa.obj"), initial_scale=155.0)
        low_sofa.pos[0] = wx_p
        low_sofa.pos[1] = wy_p - low_sofa.get_ground_offset_y()
        self.assertIsNone(room.check_item_architectural_obstruction(low_sofa))

    def test_wall_item_preserves_flush_uv_and_detects_cutaway_wall(self):
        room = VirtualRoom()
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_scale=72.0)
        off_3d = clock.get_ground_offset_y(top_down_mode=False)
        wx, wy, elev, w_rot, _, _, _, _ = room.screen_to_wall_mount(460, 280, ground_offset_y=off_3d, item_scale=clock.scale)
        clock.pos[0], clock.pos[1] = wx, wy
        clock.elevation_px = elev
        clock.rotation_y = w_rot
        u0, v0 = room.screen_to_room_uv(clock.pos[0], clock.pos[1] + off_3d, top_down_mode=False)

        # Toggle 3D -> 2D -> 3D without losing flush wall coordinate (~0.48)
        room.convert_scene_positions([clock], from_top_down=False, to_top_down=True)
        room.convert_scene_positions([clock], from_top_down=True, to_top_down=False)
        u1, v1 = room.screen_to_room_uv(clock.pos[0], clock.pos[1] + off_3d, top_down_mode=False)
        self.assertAlmostEqual(u0, u1, places=2)
        self.assertAlmostEqual(v0, v1, places=2)
        self.assertFalse(room.is_wall_item_on_cutaway(clock))

        # Rotating room 180 degrees puts that back wall onto the cutaway front side
        room.cycle_view_angle(2)
        gx, gy = room.room_uv_to_screen(u0, v0, top_down_mode=False)
        clock.pos[0], clock.pos[1] = gx, gy - off_3d
        self.assertTrue(room.is_wall_item_on_cutaway(clock))


if __name__ == "__main__":
    unittest.main()
