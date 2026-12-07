import os
import unittest
from src.furniture import FurnitureItem
from src.room import VirtualRoom


MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "models"))


class TestVirtualRoom(unittest.TestCase):
    def test_bijective_3d_uv_roundtrip(self):
        room = VirtualRoom()
        for u, v in [(0.0, 0.0), (-0.35, 0.25), (0.30, -0.40)]:
            sx, sy = room.room_uv_to_screen(u, v)
            u2, v2 = room.screen_to_room_uv(sx, sy)
            self.assertAlmostEqual(u, u2, places=3)
            self.assertAlmostEqual(v, v2, places=3)

    def test_clamp_position_respects_boundaries(self):
        room = VirtualRoom()
        cx, cy = room.clamp_position(-5000, -5000)
        u, v = room.screen_to_room_uv(cx, cy)
        self.assertGreaterEqual(u, -0.50)
        self.assertLessEqual(u, 0.50)
        self.assertGreaterEqual(v, -0.50)
        self.assertLessEqual(v, 0.50)

    def test_screen_to_wall_mount_covers_both_back_walls(self):
        room = VirtualRoom()
        _, _, elev_l, rot_l, _, _, _, h_l = room.screen_to_wall_mount(460, 290, item_scale=80.0)
        _, _, elev_r, rot_r, _, _, _, h_r = room.screen_to_wall_mount(820, 290, item_scale=80.0)
        self.assertGreater(elev_l, 20.0)
        self.assertGreater(elev_r, 20.0)
        self.assertGreater(h_l, 0)
        self.assertGreater(h_r, 0)
        self.assertNotEqual(rot_l, rot_r)

    def test_studio_canvas_shape(self):
        room = VirtualRoom()
        studio = room.get_studio_canvas(1280, 720)
        self.assertEqual(studio.shape, (720, 1280, 3))

    def test_door_and_window_obstructions(self):
        room = VirtualRoom()
        door = room.get_door_uv_zone()
        dx_p, dy_p = room.room_uv_to_screen(
            0.5 * (door["u_min"] + door["u_max"]),
            0.5 * (door["v_min"] + door["v_max"]),
        )
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        self.assertEqual(room.check_item_architectural_obstruction(wardrobe), "KAPI ÖNÜ ENGELLİ!")

        win = room.get_window_uv_zone()
        wx_p, wy_p = room.room_uv_to_screen(
            0.5 * (win["u_min"] + win["u_max"]),
            0.5 * (win["v_min"] + win["v_max"]),
        )
        wardrobe.pos[0] = wx_p
        wardrobe.pos[1] = wy_p - wardrobe.get_ground_offset_y()
        self.assertEqual(room.check_item_architectural_obstruction(wardrobe), "PENCERE ÖNÜ ENGELLİ!")

        low_sofa = FurnitureItem("Kanepe", os.path.join(MODELS_DIR, "loungeDesignSofa.obj"), initial_scale=155.0)
        low_sofa.pos[0] = wx_p
        low_sofa.pos[1] = wy_p - low_sofa.get_ground_offset_y()
        self.assertIsNone(room.check_item_architectural_obstruction(low_sofa))


if __name__ == "__main__":
    unittest.main()
