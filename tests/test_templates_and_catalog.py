import os
import tempfile
import unittest
import numpy as np
from src.catalog import AssetCatalog, determine_category, determine_scale
from src.furniture import FurnitureItem
from src.room import VirtualRoom
from src.templates import SceneHistory


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODELS_DIR = os.path.join(ASSETS_DIR, "models")


class TestCatalogAndHistory(unittest.TestCase):
    def test_catalog_discovers_wall_decor_and_excludes_structural(self):
        cat = AssetCatalog(assets_dir=ASSETS_DIR)
        ids = {it["id"]: it for it in cat.all_items}
        self.assertNotIn("wall", ids)
        self.assertNotIn("floorFull", ids)
        self.assertIn("wallClock", ids)
        self.assertIn("wallPainting", ids)
        self.assertEqual(ids["wallClock"]["name"], "Duvar Saati")
        self.assertEqual(ids["wallPainting"]["name"], "Modern Duvar Tablosu")
        self.assertIsNotNone(cat.get_thumbnail(ids["wallClock"]))
        self.assertIsNotNone(cat.get_thumbnail(ids["wallPainting"]))
        self.assertGreaterEqual(len(cat.all_items), 122)

    def test_catalog_category_filtering(self):
        cat = AssetCatalog(assets_dir=ASSETS_DIR)
        seating = cat.get_items("Koltuk & Oturma")
        self.assertGreater(len(seating), 0)
        self.assertTrue(all(it["category"] == "Koltuk & Oturma" for it in seating))

    def test_catalog_table_lamps_and_nightstand_category_and_scale(self):
        self.assertEqual(determine_category("lampRoundTable"), "Aydınlatma & Dekor")
        self.assertEqual(determine_category("lampSquareTable"), "Aydınlatma & Dekor")
        self.assertEqual(determine_scale("lampRoundTable"), 78.0)
        self.assertEqual(determine_scale("lampSquareTable"), 78.0)
        self.assertEqual(determine_category("cabinetBedDrawerTable"), "Yatak & Dolap")
        self.assertEqual(determine_scale("cabinetBedDrawerTable"), 75.0)

    def test_history_undo_redo_save_load_and_snapshot(self):
        room = VirtualRoom()
        chair = FurnitureItem("Modern Berjer", os.path.join(MODELS_DIR, "chairModernCushion.obj"), initial_pos=(640, 440), initial_scale=135.0)
        desk = FurnitureItem("Çalışma Masası", os.path.join(MODELS_DIR, "desk.obj"), initial_pos=(520, 430), initial_scale=145.0)

        with tempfile.TemporaryDirectory() as tmp:
            hist = SceneHistory(base_dir=tmp)
            hist.push_undo([chair])
            save_path = hist.save_to_disk([chair, desk])
            self.assertTrue(os.path.exists(save_path))

            undone = hist.pop_undo(MODELS_DIR, current_items=[chair, desk])
            self.assertEqual(len(undone), 1)
            self.assertEqual(undone[0].name, "Modern Berjer")

            redone = hist.pop_redo(MODELS_DIR, current_items=undone)
            self.assertEqual(len(redone), 2)

            loaded = hist.load_from_disk(MODELS_DIR)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[1].name, "Çalışma Masası")

            canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap_name = hist.export_snapshot(canvas, loaded, room=room)
            self.assertTrue(os.path.exists(os.path.join(hist.snapshots_dir, snap_name)))

    def test_corrupt_save_file_returns_none_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist = SceneHistory(base_dir=tmp)
            os.makedirs(hist.designs_dir, exist_ok=True)
            with open(hist.default_save_path, "w", encoding="utf-8") as f:
                f.write("{corrupt json")
            self.assertIsNone(hist.load_from_disk(MODELS_DIR))


if __name__ == "__main__":
    unittest.main()
