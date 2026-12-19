"""Varlık kataloğu, sahne geçmişi (Undo/Redo), kayıt izolasyonu ve paket modeli testleri.

3B model keşfini, kategori/ölçek kurallarını, geri/ileri alma ve disk kaydı işlemlerini,
bozuk kayıt güvenliğini, oda bazlı kayıt yollarını ve içe aktarılan yeni varlık paketlerini doğrular.
"""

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
    """AssetCatalog ve SceneHistory davranışlarını test eder."""

    def test_catalog_discovers_wall_decor_and_excludes_structural(self):
        """Kataloğun yapısal duvar/zemin parçalarını dışlayıp duvar dekorlarını Türkçe ad ve önizlemeyle yüklediğini doğrular."""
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
        """Belirli bir kategori adıyla sorgulanan öğelerin yalnızca o kategoriye ait olduğunu doğrular."""
        cat = AssetCatalog(assets_dir=ASSETS_DIR)
        seating = cat.get_items("Koltuk & Oturma")
        self.assertGreater(len(seating), 0)
        self.assertTrue(all(it["category"] == "Koltuk & Oturma" for it in seating))

    def test_catalog_table_lamps_and_nightstand_category_and_scale(self):
        """Masa lambaları ve komodin modellerinin doğru kategoriye ve varsayılan ölçeğe eşlendiğini doğrular."""
        self.assertEqual(determine_category("lampRoundTable"), "Aydınlatma & Dekor")
        self.assertEqual(determine_category("lampSquareTable"), "Aydınlatma & Dekor")
        self.assertEqual(determine_scale("lampRoundTable"), 78.0)
        self.assertEqual(determine_scale("lampSquareTable"), 78.0)
        self.assertEqual(determine_category("cabinetBedDrawerTable"), "Yatak & Dolap")
        self.assertEqual(determine_scale("cabinetBedDrawerTable"), 75.0)

    def test_history_undo_redo_save_load_and_snapshot(self):
        """SceneHistory'nin Undo/Redo yığınını, JSON kaydet/yükle akışını ve temiz fotoğraf (snapshot) çıktısını doğrular."""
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
        """Bozuk JSON kayıt dosyasını yüklerken hata fırlatmak yerine güvenli biçimde None döndüğünü doğrular."""
        with tempfile.TemporaryDirectory() as tmp:
            hist = SceneHistory(base_dir=tmp)
            os.makedirs(hist.designs_dir, exist_ok=True)
            with open(hist.default_save_path, "w", encoding="utf-8") as f:
                f.write("{corrupt json")
            self.assertIsNone(hist.load_from_disk(MODELS_DIR))

    def test_per_room_save_paths_are_isolated(self):
        """Farklı oda profillerinin birbirinden ayrı JSON dosyalarına kaydedilip bağımsız yüklendiğini doğrular."""
        chair = FurnitureItem("Modern Berjer", os.path.join(MODELS_DIR, "chairModernCushion.obj"), initial_pos=(640, 440), initial_scale=135.0)
        sink = FurnitureItem("Banyo Lavabosu", os.path.join(MODELS_DIR, "bathroomSink.obj"), initial_pos=(640, 440), initial_scale=120.0)

        with tempfile.TemporaryDirectory() as tmp:
            hist_std = SceneHistory(base_dir=tmp, room_id="standart")
            hist_bath = SceneHistory(base_dir=tmp, room_id="banyo")
            self.assertTrue(hist_std.default_save_path.endswith("kayitli_oda.json"))
            self.assertTrue(hist_bath.default_save_path.endswith("kayitli_banyo.json"))

            hist_std.save_to_disk([chair], room=VirtualRoom("standart"))
            hist_bath.save_to_disk([sink], room=VirtualRoom("banyo"))

            self.assertTrue(SceneHistory.has_saved_design(tmp, "standart"))
            self.assertTrue(SceneHistory.has_saved_design(tmp, "banyo"))
            self.assertFalse(SceneHistory.has_saved_design(tmp, "mutfak"))

            loaded_std = hist_std.load_from_disk(MODELS_DIR)
            loaded_bath = hist_bath.load_from_disk(MODELS_DIR)
            self.assertEqual(loaded_std[0].name, "Modern Berjer")
            self.assertEqual(loaded_bath[0].name, "Banyo Lavabosu")

    def test_imported_asset_packs_catalog_thumbnails_and_physics(self):
        """İçe aktarılan ek model paketlerinin katalogda yer aldığını, önizleme ürettiğini ve doğru fizik katmanına atandığını doğrular."""
        cat = AssetCatalog(assets_dir=ASSETS_DIR)
        ids = {it["id"]: it for it in cat.all_items}
        self.assertGreaterEqual(len(cat.all_items), 245)

        # Örnek yeni modellerin katalog, Türkçe isim ve 2B ikon doğrulaması
        for aid in ("fpCloset2", "fpBookCaseBooks", "uhiFireplace", "uhiCouchL", "uhiLightChandelier", "uhiCurtainsDouble", "uhiCarpet1"):
            self.assertIn(aid, ids)
            self.assertIsNotNone(cat.get_thumbnail(ids[aid]))

        # Fizik ve katman sınıflandırmaları doğru olmalı
        self.assertTrue(FurnitureItem("Halı", ids["uhiCarpet1"]["obj_path"]).is_floor_item)
        self.assertTrue(FurnitureItem("Avize", ids["uhiLightChandelier"]["obj_path"]).is_ceiling_item)
        self.assertTrue(FurnitureItem("Perde", ids["uhiCurtainsDouble"]["obj_path"]).is_wall_item)
        self.assertTrue(FurnitureItem("Vazo", ids["fpVase"]["obj_path"]).is_tabletop_item)
        self.assertFalse(FurnitureItem("Kitaplık", ids["fpBookCaseBooks"]["obj_path"]).is_tabletop_item)
        self.assertFalse(FurnitureItem("Raf", ids["uhiBookshelf"]["obj_path"]).is_tabletop_item)
        self.assertEqual(ids["fpBookCaseBooks"]["scale"], 154.0)
        self.assertEqual(ids["uhiBookshelf"]["scale"], 154.0)


if __name__ == "__main__":
    unittest.main()
