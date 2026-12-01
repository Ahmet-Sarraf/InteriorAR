import os
import unittest
import numpy as np
from src.furniture import FurnitureItem, render_scene_items
from src.room import VirtualRoom


MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "models"))


class TestFurniture(unittest.TestCase):
    def test_tv_unit_is_surface_provider_not_tabletop(self):
        for fname in ("cabinetTelevision.obj", "cabinetTelevisionDoors.obj"):
            unit = FurnitureItem("TV Ünitesi", os.path.join(MODELS_DIR, fname))
            self.assertTrue(unit.is_surface_provider, fname)
            self.assertFalse(unit.is_tabletop_item, fname)
            self.assertEqual(unit.render_layer, 1)

        for fname in ("televisionModern.obj", "televisionAntenna.obj", "televisionVintage.obj"):
            tv = FurnitureItem("TV", os.path.join(MODELS_DIR, fname))
            self.assertTrue(tv.is_tabletop_item, fname)
            self.assertFalse(tv.is_surface_provider, fname)
            self.assertEqual(tv.render_layer, 2)

    def test_wall_and_floor_classifications(self):
        for fname in ("wallClock.obj", "wallPainting.obj", "lampWall.obj", "bathroomMirror.obj", "kitchenCabinetUpper.obj"):
            item = FurnitureItem(fname, os.path.join(MODELS_DIR, fname))
            self.assertTrue(item.is_wall_item, fname)
            self.assertEqual(item.render_layer, 2)

        rug = FurnitureItem("Halı", os.path.join(MODELS_DIR, "rugRectangle.obj"))
        self.assertTrue(rug.is_floor_item)
        self.assertEqual(rug.render_layer, 0)

    def test_collision_detection_and_natural_pairings(self):
        sofa_a = FurnitureItem("Kanepe", os.path.join(MODELS_DIR, "loungeDesignSofa.obj"), initial_pos=(600, 450), initial_scale=150.0)
        sofa_b = FurnitureItem("Kanepe 2", os.path.join(MODELS_DIR, "loungeDesignSofa.obj"), initial_pos=(605, 452), initial_scale=150.0)
        self.assertTrue(sofa_a.overlaps_with(sofa_b))

        desk = FurnitureItem("Masa", os.path.join(MODELS_DIR, "desk.obj"), initial_pos=(600, 450), initial_scale=145.0)
        chair = FurnitureItem("Koltuk", os.path.join(MODELS_DIR, "chairDesk.obj"), initial_pos=(605, 452), initial_scale=120.0)
        self.assertFalse(desk.overlaps_with(chair))

    def test_serialization_and_clone_preserve_wall_state(self):
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(512, 420), initial_scale=72.0)
        clock.elevation_px = 128.5
        clock.is_locked = True
        clock.custom_color = (45, 45, 215)

        data = clock.to_dict()
        restored = FurnitureItem.from_dict(data, MODELS_DIR, top_down_mode=False)
        self.assertTrue(restored.is_wall_item)
        self.assertAlmostEqual(restored.elevation_px, 128.5, places=3)
        self.assertTrue(restored.is_locked)
        self.assertEqual(restored.custom_color, (45, 45, 215))

        cloned = clock.clone(offset=(10, 5))
        self.assertTrue(cloned.is_wall_item)
        self.assertAlmostEqual(cloned.elevation_px, 128.5, places=3)
        self.assertEqual(cloned.custom_color, (45, 45, 215))

    def test_render_3d_and_2d(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(640, 420), initial_scale=80.0)
        clock.elevation_px = 90.0
        clock.render(frame, top_down_mode=False)
        self.assertGreater(int(frame.sum()), 0)
        x1, y1, x2, y2 = clock.bounding_box
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)

        frame_2d = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock.rotation_x = 89.0
        clock.render(frame_2d, top_down_mode=True)
        self.assertGreater(int(frame_2d.sum()), 0)

    def test_batch_scene_render_z_occlusion_and_2d(self):
        room = VirtualRoom()
        canvas = room.get_studio_canvas(1280, 720).copy()
        rug = FurnitureItem("Halı", os.path.join(MODELS_DIR, "rugRectangle.obj"), initial_pos=(640, 485), initial_scale=200.0)
        desk = FurnitureItem("Masa", os.path.join(MODELS_DIR, "desk.obj"), initial_pos=(610, 440), initial_scale=145.0)
        chair = FurnitureItem("Koltuk", os.path.join(MODELS_DIR, "chairDesk.obj"), initial_pos=(640, 470), initial_scale=115.0)
        laptop = FurnitureItem("Laptop", os.path.join(MODELS_DIR, "laptop.obj"), initial_pos=(610, 440), initial_scale=65.0)
        laptop.elevation_px = 45.0
        fan = FurnitureItem("Tavan", os.path.join(MODELS_DIR, "ceilingFan.obj"), initial_pos=(640, 380), initial_scale=110.0)

        items = [rug, desk, chair, laptop, fan]
        render_scene_items(canvas, items, top_down_mode=False, room_yaw=room.camera_yaw, room=room)
        for it in items:
            x1, y1, x2, y2 = it.bounding_box
            self.assertGreater(x2, x1)
            self.assertGreater(y2, y1)

        # Also verify 2D top-down batch path
        bp = room.get_blueprint_canvas(1280, 720).copy()
        for it in items:
            it.rotation_x = 89.0
        render_scene_items(bp, items, top_down_mode=True, room_yaw=room.camera_yaw, room=room)
        self.assertGreater(int(bp.sum()), 0)

    def test_no_shadows_drawn_outside_mesh_bounds(self):
        bright = np.full((720, 1280, 3), 240, dtype=np.uint8)
        chair = FurnitureItem("Berjer", os.path.join(MODELS_DIR, "chairModernCushion.obj"), initial_pos=(640, 440), initial_scale=135.0)
        chair.render(bright, top_down_mode=False, draw_badges=False)
        x1, y1, x2, y2 = chair.bounding_box
        # Pixels below the chair's bottom edge must remain untouched (no cast shadow)
        self.assertTrue(np.all(bright[y2 + 2:y2 + 16, x1:x2] == 240))

        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(500, 300), initial_scale=80.0)
        clock.elevation_px = 90.0
        render_scene_items(bright, [clock], top_down_mode=False)
        cx1, cy1, cx2, cy2 = clock.bounding_box
        self.assertTrue(np.all(bright[cy2 + 2:cy2 + 16, cx1:cx2] == 240))


if __name__ == "__main__":
    unittest.main()
