import csv
import os
import tempfile
import unittest
import numpy as np
from src.catalog import AssetCatalog, determine_category, determine_scale
from src.room import VirtualRoom
from src.templates import RoomTemplates, SceneHistory


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODELS_DIR = os.path.join(ASSETS_DIR, "models")


class TestCatalogAndTemplates(unittest.TestCase):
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

    def test_catalog_turkish_tolerant_search(self):
        cat = AssetCatalog(assets_dir=ASSETS_DIR)
        res_ascii = cat.get_items("TÜMÜ", query="duvar saati")
        res_tr = cat.get_items("TÜMÜ", query="Duvar Saati")
        res_empty = cat.get_items("TÜMÜ", query="varolmayanurun123")
        self.assertTrue(any(it["id"] == "wallClock" for it in res_ascii))
        self.assertEqual([it["id"] for it in res_ascii], [it["id"] for it in res_tr])
        self.assertEqual(res_empty, [])

    def test_export_bom_csv(self):
        room = VirtualRoom()
        with tempfile.TemporaryDirectory() as tmp:
            hist = SceneHistory(base_dir=tmp)
            items, _ = RoomTemplates.load_preset("salon", MODELS_DIR, top_down_mode=False, room=room)
            # Duplicate first item to verify grouping/quantity aggregation
            items.append(items[0].clone())
            out_path, fname, uniq_cnt, tot_cnt = hist.export_bom(items, room=room)
            self.assertTrue(os.path.exists(out_path))
            self.assertTrue(fname.endswith(".csv"))
            self.assertEqual(tot_cnt, len(items))
            self.assertEqual(uniq_cnt, len(items) - 1)
            with open(out_path, "r", encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0][1], "Ürün Adı")
            self.assertEqual(len(rows), uniq_cnt + 1)

    def test_presets_load(self):
        room = VirtualRoom()
        for key in ("salon", "ofis", "yatak"):
            items, title = RoomTemplates.load_preset(key, MODELS_DIR, top_down_mode=False, room=room)
            self.assertGreater(len(items), 0, key)
            self.assertTrue(bool(title))

    def test_presets_preserve_room_uv_when_rotated_or_resized(self):
        ref_room = VirtualRoom(size_idx=0, view_angle_idx=0)
        ref_items, _ = RoomTemplates.load_preset("salon", MODELS_DIR, top_down_mode=False, room=ref_room)
        ref_uvs = [
            ref_room.screen_to_room_uv(
                it.pos[0], it.pos[1] + it.get_ground_offset_y(top_down_mode=False), top_down_mode=False
            )
            for it in ref_items
        ]

        rot_room = VirtualRoom(size_idx=2, view_angle_idx=2)
        rot_items, _ = RoomTemplates.load_preset("salon", MODELS_DIR, top_down_mode=False, room=rot_room)
        for it, (u0, v0) in zip(rot_items, ref_uvs):
            u1, v1 = rot_room.screen_to_room_uv(
                it.pos[0], it.pos[1] + it.get_ground_offset_y(top_down_mode=False), top_down_mode=False
            )
            self.assertAlmostEqual(u0, max(-0.46, min(0.46, u0)), delta=0.02)
            self.assertAlmostEqual(u1, max(-0.46, min(0.46, u0)), delta=0.02)
            self.assertAlmostEqual(v1, max(-0.46, min(0.46, v0)), delta=0.02)

    def test_history_undo_redo_and_save_load_across_modes(self):
        room = VirtualRoom()
        with tempfile.TemporaryDirectory() as tmp:
            hist = SceneHistory(base_dir=tmp)
            items_3d, _ = RoomTemplates.load_preset("ofis", MODELS_DIR, top_down_mode=False, room=room)
            orig_uvs = [
                room.screen_to_room_uv(
                    it.pos[0], it.pos[1] + it.get_ground_offset_y(top_down_mode=False), top_down_mode=False
                )
                for it in items_3d
            ]

            hist.push_undo(items_3d, room=room, top_down_mode=False, ar_camera_mode=False)
            save_path = hist.save_to_disk(items_3d, room=room, top_down_mode=False, ar_camera_mode=False)
            self.assertTrue(os.path.exists(save_path))

            # Undo while in 2D mode
            restored_2d = hist.pop_undo(models_dir=MODELS_DIR, top_down_mode=True, room=room, current_items=items_3d)
            self.assertEqual(len(restored_2d), len(items_3d))
            for it, (u0, v0) in zip(restored_2d, orig_uvs):
                u1, v1 = room.screen_to_room_uv(it.pos[0], it.pos[1], top_down_mode=True)
                self.assertAlmostEqual(u0, u1, delta=0.02)
                self.assertAlmostEqual(v0, v1, delta=0.02)

            # Redo while in 2D mode
            redo_2d = hist.pop_redo(models_dir=MODELS_DIR, top_down_mode=True, room=room, current_items=restored_2d)
            self.assertEqual(len(redo_2d), len(items_3d))

            # Load 3D save into 2D mode
            loaded_2d = hist.load_from_disk(MODELS_DIR, top_down_mode=True, room=room)
            self.assertEqual(len(loaded_2d), len(items_3d))
            for it, (u0, v0) in zip(loaded_2d, orig_uvs):
                u1, v1 = room.screen_to_room_uv(it.pos[0], it.pos[1], top_down_mode=True)
                self.assertAlmostEqual(u0, u1, delta=0.02)
                self.assertAlmostEqual(v0, v1, delta=0.02)

            # Snapshot in AR mode
            canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
            snap_name = hist.export_snapshot(canvas, items_3d, top_down_mode=False, room=room, ar_camera_mode=True)
            self.assertTrue(os.path.exists(os.path.join(hist.snapshots_dir, snap_name)))

    def test_catalog_table_lamps_and_nightstand_category_and_scale(self):
        self.assertEqual(determine_category("lampRoundTable"), "Aydınlatma & Dekor")
        self.assertEqual(determine_category("lampSquareTable"), "Aydınlatma & Dekor")
        self.assertEqual(determine_scale("lampRoundTable"), 78.0)
        self.assertEqual(determine_scale("lampSquareTable"), 78.0)
        self.assertEqual(determine_category("cabinetBedDrawerTable"), "Yatak & Dolap")
        self.assertEqual(determine_scale("cabinetBedDrawerTable"), 75.0)

    def test_legacy_room_dict_resets_rotated_view_angle(self):
        room = VirtualRoom()
        room.cycle_view_angle(2)
        self.assertEqual(room.view_angle_idx, 2)
        room.from_dict({"floor_id": "oak", "wall_id": "ivory", "size_id": "standart"})
        self.assertEqual(room.view_angle_idx, 0)


if __name__ == "__main__":
    unittest.main()
