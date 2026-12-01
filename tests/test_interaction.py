import os
import time
import unittest
import numpy as np

from src.physics import (
    compute_left_hand_anchor_transform,
    compute_smart_alignment,
    step_left_hand_transform,
    update_scene_physics,
)
from src.controller import StudioController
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
        ds, dr, axis, idle = step_left_hand_transform(0.5, 0.4, None, 0.0, 10.0)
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

    def test_anchor_transform_handles_slow_drag_and_diagonal_lift(self):
        # Even 1px/frame slow vertical lift with diagonal arm drift (dx=24, dy_up=30) locks to SCALE
        axis = None
        new_scale, new_rot = 135.0, 215.0
        for step in range(1, 31):
            new_scale, new_rot, axis = compute_left_hand_anchor_transform(
                total_dx=step * 0.8,
                total_dy_up=step * 1.0,
                start_scale=135.0,
                start_rot=215.0,
                active_axis=axis,
            )
        self.assertEqual(axis, "SCALE")
        self.assertGreater(new_scale, 155.0)
        self.assertEqual(new_rot, 215.0)

        # Horizontal drag locks to ROTATE and snaps near wall cardinal (125°)
        s_rot, r_rot, ax_rot = compute_left_hand_anchor_transform(
            total_dx=-112.0, total_dy_up=12.0, start_scale=135.0, start_rot=215.0, active_axis=None
        )
        self.assertEqual(ax_rot, "ROTATE")
        self.assertEqual(s_rot, 135.0)
        self.assertEqual(r_rot, 125.0)

    def test_left_hand_pinch_drag_release_and_clutching(self):
        ctrl = StudioController(BASE_DIR, has_camera=False)
        item = ctrl.scene_items[0]
        orig_scale = item.scale

        def make_hand(cx, cy, tip_dist=12.0):
            lm = [(cx, cy + 50, 0.0)] * 21
            lm[0] = (cx, cy + 60, 0.0)
            lm[5] = (cx - 18, cy, 0.0)
            lm[9] = (cx, cy - 5, 0.0)
            lm[17] = (cx + 22, cy + 5, 0.0)
            lm[4] = (cx - 6, cy - 25, 0.0)
            lm[8] = (cx - 6 + tip_dist, cy - 25, 0.0)
            return lm

        # 1. Start pinch at y=420 and drag smoothly up to y=300 (120px lift)
        for y in np.linspace(420, 300, 14):
            ctrl.process_left_hand(make_hand(300, float(y), tip_dist=12.0), HandTracker)
        self.assertTrue(ctrl.is_scaling_mode)
        scaled_first = item.scale
        self.assertGreater(scaled_first, orig_scale + 70.0)

        # 2. Loosening pinch (enters hysteresis band 21px while arm begins dropping) freezes scale!
        ctrl.process_left_hand(make_hand(300, 320.0, tip_dist=21.0), HandTracker)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)

        # 3. Release pinch completely -> zero scale jump!
        ctrl.process_left_hand(make_hand(300, 320.0, tip_dist=60.0), HandTracker)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)
        time.sleep(0.10)
        ctrl.process_left_hand(make_hand(300, 320.0, tip_dist=60.0), HandTracker)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)

        # 4. Clutching: wait past re-arm cooldown while lowering open hand back to y=430
        time.sleep(0.30)
        for y in (370.0, 410.0, 430.0):
            ctrl.process_left_hand(make_hand(300, y, tip_dist=60.0), HandTracker)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)

        # 5. Second pinch & lift from y=430 -> y=340 scales even higher from previous scale
        for y in np.linspace(430, 340, 12):
            ctrl.process_left_hand(make_hand(300, float(y), tip_dist=12.0), HandTracker)
        self.assertGreater(item.scale, scaled_first + 40.0)

    def test_lowering_hand_and_rest_zone_ignore_accidental_pinch(self):
        ctrl = StudioController(BASE_DIR, has_camera=False)
        item = ctrl.scene_items[0]
        orig_scale = item.scale

        def make_hand(cx, cy, tip_dist=12.0):
            lm = [(cx, cy + 50, 0.0)] * 21
            lm[0] = (cx, cy + 60, 0.0)
            lm[5] = (cx - 18, cy, 0.0)
            lm[9] = (cx, cy - 5, 0.0)
            lm[17] = (cx + 22, cy + 5, 0.0)
            lm[4] = (cx - 6, cy - 25, 0.0)
            lm[8] = (cx - 6 + tip_dist, cy - 25, 0.0)
            return lm

        # 1. Rapidly lowering hand downward with relaxed/close fingers must NEVER trigger scaling
        for y in range(260, 520, 22):
            ctrl.process_left_hand(make_hand(300, float(y), tip_dist=12.0), HandTracker, frame_h=720)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertEqual(item.scale, orig_scale)

        # 2. Holding hand in the bottom rest zone (palm_y > 0.78 * 720) must NEVER trigger scaling
        for _ in range(6):
            ctrl.process_left_hand(make_hand(300, 580.0, tip_dist=12.0), HandTracker, frame_h=720)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertEqual(item.scale, orig_scale)

        # 3. Single-frame noisy pinch followed by open hand must NOT trigger scaling
        ctrl.process_left_hand(make_hand(300, 380.0, tip_dist=12.0), HandTracker, frame_h=720)
        ctrl.process_left_hand(make_hand(300, 380.0, tip_dist=12.0), HandTracker, frame_h=720)
        ctrl.process_left_hand(make_hand(300, 380.0, tip_dist=50.0), HandTracker, frame_h=720)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertEqual(item.scale, orig_scale)

    def test_physics_updates_architectural_obstruction_flag(self):
        room = VirtualRoom()
        door = room.get_door_uv_zone()
        dx_p, dy_p = room.room_uv_to_screen(0.5 * (door["u_min"] + door["u_max"]), 0.5 * (door["v_min"] + door["v_max"]))
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        update_scene_physics([wardrobe], room=room)
        self.assertEqual(wardrobe.obstruction_warning, "KAPI ÖNÜ ENGELLİ!")

    def test_palette_menu_avoids_top_toolbar_for_high_items(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        btns = UIOverlay.draw_palette_menu(frame, (500, 190))
        for b in btns:
            self.assertGreaterEqual(b["bbox"][1], 134)

    def test_controller_lock_guard_blocks_keyboard_and_palette(self):
        ctrl = StudioController(BASE_DIR, has_camera=False)
        item = ctrl.scene_items[0]
        orig_rot = item.rotation_y
        orig_scale = item.scale
        orig_color = item.custom_color

        ctrl.apply_palette_button({"action": "toggle_lock"})
        self.assertTrue(item.is_locked)

        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        ctrl.handle_key(ord('r'), base_bg, base_bg, 1280, 720)
        ctrl.handle_key(ord('+'), base_bg, base_bg, 1280, 720)
        ctrl.handle_key(ord('c'), base_bg, base_bg, 1280, 720)
        ctrl.apply_palette_button({"action": "rotate"})
        ctrl.apply_palette_button({"action": "delete"})

        self.assertEqual(item.rotation_y, orig_rot)
        self.assertEqual(item.scale, orig_scale)
        self.assertEqual(item.custom_color, orig_color)
        self.assertIn(item, ctrl.scene_items)

    def test_mouse_wheel_coalesces_undo_steps(self):
        ctrl = StudioController(BASE_DIR, has_camera=False)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        mouse_state = {
            "pos": (640, 440),
            "down": False,
            "clicked": False,
            "released": False,
            "right_clicked": False,
            "wheel_delta": 0,
            "last_move_time": time.time(),
        }
        for _ in range(10):
            mouse_state["wheel_delta"] = 1
            ctrl.process_pointer(None, None, None, mouse_state, base_bg, 1280, 720, time.time())
        self.assertEqual(len(ctrl.history.undo_stack), 1)

    def test_fresh_spawn_trashed_restores_on_undo(self):
        ctrl = StudioController(BASE_DIR, has_camera=False)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        card = ctrl.drawer.catalog.all_items[0]
        ctrl.spawn_catalog_item(card, (600, 450))
        self.assertEqual(len(ctrl.scene_items), 2)

        # Drop freshly spawned item directly onto TrashCan
        ctrl.release_held_item(allow_trash=True, cursor_pt=ctrl.trash_can.center)
        self.assertEqual(len(ctrl.scene_items), 1)

        # Undo should bring back the trashed item
        ctrl.trigger_toolbar_action("undo", base_bg)
        self.assertEqual(len(ctrl.scene_items), 2)

    def test_turkish_unicode_search_and_non_ascii_shortcut_safety(self):
        ctrl = StudioController(BASE_DIR, has_camera=False)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)

        # Pressing Turkish 'İ' (304) or 'ı' (305) outside search must NOT clear room ('0'=48) or load preset ('1'=49)
        orig_count = len(ctrl.scene_items)
        ctrl.handle_key(ord("İ"), base_bg, base_bg, 1280, 720)
        ctrl.handle_key(ord("ı"), base_bg, base_bg, 1280, 720)
        self.assertEqual(len(ctrl.scene_items), orig_count)
        self.assertIsNone(ctrl.active_preset)

        # Inside drawer search, Turkish characters must be accepted and matched
        ctrl.handle_key(ord("/"), base_bg, base_bg, 1280, 720)
        for ch in "çalışma":
            ctrl.handle_key(ord(ch), base_bg, base_bg, 1280, 720)
        self.assertEqual(ctrl.drawer.search_query, "çalışma")
        self.assertGreater(len(ctrl.drawer.filtered_items), 0)

    def test_roi_overlays_and_cutaway_wall_render_pipeline(self):
        ctrl = StudioController(BASE_DIR, has_camera=False)
        # Mount a wall clock on back wall, then rotate room 180° so it sits on cutaway wall
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_scale=72.0)
        off_3d = clock.get_ground_offset_y(top_down_mode=False)
        wx, wy, elev, w_rot, _, _, _, _ = ctrl.room.screen_to_wall_mount(460, 280, ground_offset_y=off_3d, item_scale=clock.scale)
        clock.pos[0], clock.pos[1] = wx, wy
        clock.elevation_px = elev
        clock.rotation_y = w_rot
        ctrl.scene_items.append(clock)

        # Place a wardrobe blocking the door to exercise draw_architectural_zones ROI path
        door = ctrl.room.get_door_uv_zone()
        dx_p, dy_p = ctrl.room.room_uv_to_screen(0.5 * (door["u_min"] + door["u_max"]), 0.5 * (door["v_min"] + door["v_max"]))
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        ctrl.scene_items.append(wardrobe)

        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        # Rotate room twice (180°) so clock becomes cutaway
        ctrl.trigger_toolbar_action("rotate_room", base_bg)
        ctrl.trigger_toolbar_action("rotate_room", base_bg)
        self.assertTrue(ctrl.room.is_wall_item_on_cutaway(clock))

        display = ctrl.room.get_studio_canvas(1280, 720).copy()
        ctrl.active_guides = [
            {"type": "vertical", "coord": 640, "from": (640, 510), "to": (640, 440), "is_center": True, "label": "MERKEZ X"},
            {"type": "ruler", "from": (640, 440), "to": (720, 440), "is_wall": True, "label": "Duvar: 40 cm"},
        ]
        ctrl.left_ctrl_pt = (320.0, 400.0)
        ctrl.left_anchor_visual_pt = (320.0, 460.0)
        ctrl.left_active_axis = "SCALE"
        ctrl.target_scale_item = ctrl.scene_items[0]
        ctrl.is_scaling_mode = True
        ctrl.render(display, display, display, None, (None, None), 60.0)
        self.assertEqual(display.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
