import os
import time
import unittest
import numpy as np

from main import compute_smart_alignment, step_left_hand_transform, update_scene_physics
from src.cursor import AirCursor
from src.drawer import FurnitureDrawer
from src.furniture import FurnitureItem
from src.gesture import DwellTimer
from src.hand_tracker import HandTracker
from src.room import VirtualRoom
from src.trash import TrashCan
from src.ui import UIOverlay


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODELS_DIR = os.path.join(ASSETS_DIR, "models")


class TestInteraction(unittest.TestCase):
    def test_one_euro_cursor_smoothing(self):
        cursor = AirCursor()
        p1 = cursor.update((500, 400))
        self.assertEqual(p1, (500, 400))
        p2 = cursor.update((540, 420))
        self.assertIsNotNone(p2)
        self.assertGreaterEqual(p2[0], 500)
        self.assertLessEqual(p2[0], 540)

    def test_dwell_timer_triggers_and_resets_on_drift(self):
        timer = DwellTimer(target_time=0.05, max_drift_px=20)
        prog, trig = timer.update((100, 100), "BTN")
        self.assertFalse(trig)
        self.assertEqual(prog, 0.0)
        time.sleep(0.06)
        prog, trig = timer.update((105, 102), "BTN")
        self.assertTrue(trig)
        self.assertEqual(prog, 1.0)
        # Drift past max_drift_px resets timer
        prog, trig = timer.update((200, 200), "BTN")
        self.assertFalse(trig)
        self.assertEqual(prog, 0.0)

    def test_hand_tracker_pinch_hysteresis(self):
        lm = [(0, 0, 0.0)] * 21
        lm[4] = (100, 100, 0.0)
        lm[8] = (145, 100, 0.0)  # distance = 45px
        is_pinch_off, _, _, dist = HandTracker.get_pinch(lm, threshold_px=42, was_pinching=False)
        self.assertFalse(is_pinch_off)
        self.assertAlmostEqual(dist, 45.0, places=2)
        # With hysteresis, 45px stays latched while threshold_px + 8 == 50px
        is_pinch_on, _, _, _ = HandTracker.get_pinch(lm, threshold_px=42, was_pinching=True)
        self.assertTrue(is_pinch_on)

    def test_drawer_pagination_and_trash_hit(self):
        drawer = FurnitureDrawer(assets_dir=ASSETS_DIR, screen_w=1280, screen_h=720)
        drawer.open()
        drawer.page_next()
        self.assertGreater(drawer.target_scroll_x, 0.0)
        drawer.page_prev()
        self.assertEqual(drawer.target_scroll_x, 0.0)

        trash = TrashCan(center=(170, 642))
        self.assertTrue(trash.contains_point((170, 642)))
        self.assertFalse(trash.contains_point((640, 164)))  # Upper back wall must stay clear
        self.assertFalse(trash.contains_point((640, 440)))

    def test_drawer_search_and_ui_original_color_button(self):
        drawer = FurnitureDrawer(assets_dir=ASSETS_DIR, screen_w=1280, screen_h=720)
        drawer.open()
        drawer.current_height = float(drawer.max_height)
        drawer.append_search_char("s")
        drawer.append_search_char("a")
        drawer.append_search_char("a")
        drawer.append_search_char("t")
        self.assertTrue(any(it["id"] == "wallClock" for it in drawer.filtered_items))

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        drawer.draw(frame, cursor_pos=(640, 560))
        self.assertIsNotNone(drawer.search_box_bbox)
        self.assertIsNotNone(drawer.clear_btn_bbox)
        self.assertEqual(drawer.check_category_click((drawer.clear_btn_bbox[0] + 2, drawer.clear_btn_bbox[1] + 2)), "SEARCH_CLEAR")
        drawer.clear_search()
        self.assertEqual(drawer.search_query, "")

        btns = UIOverlay.draw_palette_menu(frame, (640, 400))
        self.assertTrue(any(b.get("action") == "reset_color" for b in btns))
        tb_btns, _ = UIOverlay.draw_top_toolbar(frame, False)
        self.assertTrue(any(b.get("id") == "export_bom" for b in tb_btns))

    def test_tabletop_elevation_stacking_on_tv_unit(self):
        tv_unit = FurnitureItem("TV Ünitesi", os.path.join(MODELS_DIR, "cabinetTelevision.obj"), initial_pos=(640, 440), initial_scale=145.0)
        tv = FurnitureItem("Modern TV", os.path.join(MODELS_DIR, "televisionModern.obj"), initial_pos=(640, 440), initial_scale=108.0)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tv_unit.render(frame)
        tv.render(frame)
        update_scene_physics([tv_unit, tv])
        self.assertGreater(tv.elevation_px, 10.0)
        self.assertEqual(tv_unit.elevation_px, 0.0)

    def test_wall_item_smart_alignment_mounts_on_wall(self):
        room = VirtualRoom()
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(480, 270), initial_scale=72.0)
        wx, wy, guides = compute_smart_alignment(480, 270, clock, [clock], 1280, 720, top_down_mode=False, room=room)
        self.assertGreater(clock.elevation_px, 30.0)
        self.assertTrue(any(g["type"] == "wall_3d" for g in guides))
        self.assertGreater(wx, 0)
        self.assertGreater(wy, 0)

        # Compact decor/TV dragged onto upper wall also mounts onto the wall automatically and persists through physics
        tv = FurnitureItem("Modern TV", os.path.join(MODELS_DIR, "televisionModern.obj"), initial_pos=(420, 240), initial_scale=108.0)
        tx, ty, tv_guides = compute_smart_alignment(420, 240, tv, [tv], 1280, 720, top_down_mode=False, room=room)
        tv.pos[0], tv.pos[1] = tx, ty
        update_scene_physics([tv], room=room)
        self.assertTrue(tv.is_wall_item)
        self.assertGreater(tv.elevation_px, 30.0)
        self.assertTrue(any(g["type"] == "wall_3d" for g in tv_guides))

    def test_left_hand_axis_lock_prevents_cross_axis_drift(self):
        # Micro tremor inside deadzone does nothing
        ds, dr, axis, idle = step_left_hand_transform(1.0, 0.9, None, 0.0, 10.0)
        self.assertEqual(ds, 0.0)
        self.assertEqual(dr, 0.0)

        # Vertical scaling with slight horizontal wobble locks to SCALE and zeroes rotation
        ds, dr, axis, idle = step_left_hand_transform(2.2, 8.0, None, 0.0, 10.1)
        self.assertEqual(axis, "SCALE")
        self.assertGreater(ds, 0.0)
        self.assertEqual(dr, 0.0)

        # Horizontal rotation with slight vertical wobble locks to ROTATE and zeroes scale
        ds2, dr2, axis2, _ = step_left_hand_transform(9.0, 2.5, None, 0.0, 10.2)
        self.assertEqual(axis2, "ROTATE")
        self.assertEqual(ds2, 0.0)
        self.assertGreater(dr2, 0.0)

    def test_physics_updates_architectural_obstruction_flag(self):
        room = VirtualRoom()
        door = room.get_door_uv_zone()
        dx_p, dy_p = room.room_uv_to_screen(0.5 * (door["u_min"] + door["u_max"]), 0.5 * (door["v_min"] + door["v_max"]))
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        update_scene_physics([wardrobe], room=room)
        self.assertEqual(wardrobe.obstruction_warning, "KAPI ÖNÜ ENGELLİ!")


if __name__ == "__main__":
    unittest.main()
