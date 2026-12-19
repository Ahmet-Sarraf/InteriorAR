"""Mobilya sınıflandırması, çarpışma, serileştirme ve 3B sahne çizim/seçim testleri.

Mobilya katmanlarının (zemin, yüzey sağlayıcı, masaüstü, duvar) doğru ayrışmasını,
çarpışma/doğal eşleşme kurallarını, Z-sıralı toplu çizimi ve 3B piksel seçimini doğrular.
"""

import os
import unittest
import numpy as np
from src.furniture import FurnitureItem, render_scene_items
from src.room import VirtualRoom
from src.scene_render import pick_scene_item_at_point


MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "models"))


class TestFurniture(unittest.TestCase):
    """FurnitureItem kuralları, 3B render ve 3B seçim davranışlarını test eder."""

    def test_tv_unit_is_surface_provider_not_tabletop(self):
        """TV ünitesi ve mutfak alt dolabının yüzey sağlayıcı, TV'lerin masaüstü öğe olduğunu doğrular."""
        # TV üniteleri üzerine eşya konulabilen 1. katman mobilyalar olmalıdır
        for fname in ("cabinetTelevision.obj", "cabinetTelevisionDoors.obj"):
            unit = FurnitureItem("TV Ünitesi", os.path.join(MODELS_DIR, fname))
            self.assertTrue(unit.is_surface_provider, fname)
            self.assertFalse(unit.is_tabletop_item, fname)
            self.assertEqual(unit.render_layer, 1)

        # TV modelleri masaüstü öğe olarak 2. katmanda çizilmelidir
        for fname in ("televisionModern.obj", "televisionAntenna.obj", "televisionVintage.obj"):
            tv = FurnitureItem("TV", os.path.join(MODELS_DIR, fname))
            self.assertTrue(tv.is_tabletop_item, fname)
            self.assertFalse(tv.is_surface_provider, fname)
            self.assertEqual(tv.render_layer, 2)

        desk_chair = FurnitureItem("Çalışma Koltuğu", os.path.join(MODELS_DIR, "chairDesk.obj"))
        self.assertFalse(desk_chair.is_surface_provider)

        kitchen_cab = FurnitureItem("Mutfak Alt Dolabı", os.path.join(MODELS_DIR, "kitchenCabinet.obj"))
        self.assertTrue(kitchen_cab.is_surface_provider)

    def test_wall_and_floor_classifications(self):
        """Duvar aksesuarlarının 2. katmanda, halıların ise zemin (0. katman) olarak sınıflandığını doğrular."""
        for fname in ("wallClock.obj", "wallPainting.obj", "lampWall.obj", "bathroomMirror.obj", "kitchenCabinetUpper.obj"):
            item = FurnitureItem(fname, os.path.join(MODELS_DIR, fname))
            self.assertTrue(item.is_wall_item, fname)
            self.assertEqual(item.render_layer, 2)

        rug = FurnitureItem("Halı", os.path.join(MODELS_DIR, "rugRectangle.obj"))
        self.assertTrue(rug.is_floor_item)
        self.assertEqual(rug.render_layer, 0)

    def test_collision_detection_and_natural_pairings(self):
        """Benzer büyük eşyaların çakışma ürettiğini, masa-sandalye gibi doğal ikililerin izinli olduğunu doğrular."""
        sofa_a = FurnitureItem("Kanepe", os.path.join(MODELS_DIR, "loungeDesignSofa.obj"), initial_pos=(600, 450), initial_scale=150.0)
        sofa_b = FurnitureItem("Kanepe 2", os.path.join(MODELS_DIR, "loungeDesignSofa.obj"), initial_pos=(605, 452), initial_scale=150.0)
        self.assertTrue(sofa_a.overlaps_with(sofa_b))

        desk = FurnitureItem("Masa", os.path.join(MODELS_DIR, "desk.obj"), initial_pos=(600, 450), initial_scale=145.0)
        chair = FurnitureItem("Koltuk", os.path.join(MODELS_DIR, "chairDesk.obj"), initial_pos=(605, 452), initial_scale=120.0)
        self.assertFalse(desk.overlaps_with(chair))

    def test_serialization_and_clone_preserve_wall_state(self):
        """JSON sözlüğüne dönüştürme (to_dict/from_dict) ve kopyalamanın duvar, yükseklik, kilit ve renk bilgilerini koruduğunu doğrular."""
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(512, 420), initial_scale=72.0)
        clock.elevation_px = 128.5
        clock.is_locked = True
        clock.custom_color = (45, 45, 215)

        data = clock.to_dict()
        restored = FurnitureItem.from_dict(data, MODELS_DIR)
        self.assertTrue(restored.is_wall_item)
        self.assertAlmostEqual(restored.elevation_px, 128.5, places=3)
        self.assertTrue(restored.is_locked)
        self.assertEqual(restored.custom_color, (45, 45, 215))

        cloned = clock.clone(offset=(10, 5))
        self.assertTrue(cloned.is_wall_item)
        self.assertAlmostEqual(cloned.elevation_px, 128.5, places=3)
        self.assertEqual(cloned.custom_color, (45, 45, 215))

    def test_render_3d(self):
        """Tek bir 3B mobilyanın kare üzerine çizilip geçerli bir sınırlayıcı kutu ürettiğini doğrular."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(640, 420), initial_scale=80.0)
        clock.elevation_px = 90.0
        clock.render(frame)
        self.assertGreater(int(frame.sum()), 0)
        x1, y1, x2, y2 = clock.bounding_box
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)

    def test_batch_scene_render_z_occlusion(self):
        """Zemin, masa, sandalye, masaüstü laptop ve tavan fanının toplu Z-sıralı çizimde geçerli sınır kutusu ürettiğini doğrular."""
        room = VirtualRoom()
        canvas = room.get_studio_canvas(1280, 720).copy()
        rug = FurnitureItem("Halı", os.path.join(MODELS_DIR, "rugRectangle.obj"), initial_pos=(640, 485), initial_scale=200.0)
        desk = FurnitureItem("Masa", os.path.join(MODELS_DIR, "desk.obj"), initial_pos=(610, 440), initial_scale=145.0)
        chair = FurnitureItem("Koltuk", os.path.join(MODELS_DIR, "chairDesk.obj"), initial_pos=(640, 470), initial_scale=115.0)
        laptop = FurnitureItem("Laptop", os.path.join(MODELS_DIR, "laptop.obj"), initial_pos=(610, 440), initial_scale=65.0)
        laptop.elevation_px = 45.0
        fan = FurnitureItem("Tavan", os.path.join(MODELS_DIR, "ceilingFan.obj"), initial_pos=(640, 380), initial_scale=110.0)

        items = [rug, desk, chair, laptop, fan]
        render_scene_items(canvas, items, room=room)
        for it in items:
            x1, y1, x2, y2 = it.bounding_box
            self.assertGreater(x2, x1)
            self.assertGreater(y2, y1)

    def test_no_shadows_drawn_outside_mesh_bounds(self):
        """Mobilya ve duvar öğelerinin kendi 3B mesh sınırlarının altına taşan sahte gölge çizmediğini doğrular."""
        bright = np.full((720, 1280, 3), 240, dtype=np.uint8)
        chair = FurnitureItem("Berjer", os.path.join(MODELS_DIR, "chairModernCushion.obj"), initial_pos=(640, 440), initial_scale=135.0)
        chair.render(bright, draw_badges=False)
        x1, y1, x2, y2 = chair.bounding_box
        self.assertTrue(np.all(bright[y2 + 2:y2 + 16, x1:x2] == 240))

        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(500, 300), initial_scale=80.0)
        clock.elevation_px = 90.0
        render_scene_items(bright, [clock])
        cx1, cy1, cx2, cy2 = clock.bounding_box
        self.assertTrue(np.all(bright[cy2 + 2:cy2 + 16, cx1:cx2] == 240))

    def test_3d_pick_selects_chair_in_front_and_behind_table_accurately(self):
        """3B derinlik tabanlı piksel seçiminin masa önündeki/arkasındaki sandalyeleri, laptopu ve alttaki halıyı doğru ayırdığını doğrular."""
        room = VirtualRoom()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rug = FurnitureItem("Halı", os.path.join(MODELS_DIR, "rugRectangle.obj"), initial_pos=(640, 465), initial_scale=210.0)
        table = FurnitureItem("Masa", os.path.join(MODELS_DIR, "table.obj"), initial_pos=(640, 450), initial_scale=138.0)
        # Ön sandalye: pos[1]=430 < table.pos[1]=450 olsa bile zeminde masanın önündedir!
        front_chair = FurnitureItem("Ön Sandalye", os.path.join(MODELS_DIR, "chair.obj"), initial_pos=(655, 430), initial_scale=122.0)
        # Arka sandalye: masanın arkasında, ancak sırtlığı masa tablasının üstünden görünür
        back_chair = FurnitureItem("Arka Sandalye", os.path.join(MODELS_DIR, "chair.obj"), initial_pos=(620, 395), initial_scale=122.0)
        laptop = FurnitureItem("Laptop", os.path.join(MODELS_DIR, "laptop.obj"), initial_pos=(615, 435), initial_scale=68.0)
        laptop.elevation_px = table.get_surface_height_px()

        items = [rug, table, front_chair, back_chair, laptop]
        render_scene_items(frame, items, hovered_item=front_chair, room=room)

        # 1. Masanın önündeki sandalyenin gövdesi/oturma yeri Masanın 2B kutusu içinde olsa da Ön Sandalye seçilmeli
        self.assertIs(pick_scene_item_at_point(items, (655, 435), room=room), front_chair)
        self.assertIs(pick_scene_item_at_point(items, (655, 415), room=room), front_chair)

        # 2. Masanın arkasındaki sandalyenin masa tablasından ve laptoptan yukarı taşan sırtlığı seçilebilmeli
        self.assertIs(pick_scene_item_at_point(items, (635, 344), room=room), back_chair)

        # 3. Masanın üzerindeki laptop doğrudan seçilebilmeli, yanındaki boş masa tablası Masayı seçmeli
        self.assertIs(pick_scene_item_at_point(items, (615, int(435 - laptop.elevation_px)), room=room), laptop)
        self.assertIs(pick_scene_item_at_point(items, (590, 442), room=room), table)

        # 4. Masanın 2B dikdörtgen kutusunun boş üst köşesinde Masa seçilmemeli; bacaklar arasındaki zeminde Halı seçilmeli
        tx1, ty1, _, _ = table.bounding_box
        self.assertIsNone(pick_scene_item_at_point([rug, table], (tx1 + 4, ty1 + 4), room=room))
        self.assertIs(pick_scene_item_at_point([rug, table], (695, 440), room=room), rug)


if __name__ == "__main__":
    unittest.main()
