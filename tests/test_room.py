"""Sanal 3B oda geometrisi, projeksiyon, duvar montajı ve mimari engel testleri.

VirtualRoom sınıfının 3B UV <-> 2B ekran dönüşümlerini, oda sınır kırpmasını, arka duvarlara
montaj hesabını, kapı/pencere engel denetimini ve 6 farklı oda profilini doğrular.
"""

import os
import unittest
from src.furniture import FurnitureItem
from src.room import VirtualRoom


MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "models"))


class TestVirtualRoom(unittest.TestCase):
    """VirtualRoom koordinat dönüşümü, engel tespiti ve oda önayar testleri."""

    def test_bijective_3d_uv_roundtrip(self):
        """Oda zemin UV koordinatlarının ekran piksellerine dönüştürülüp kayıpsız geri okunduğunu doğrular."""
        room = VirtualRoom()
        for u, v in [(0.0, 0.0), (-0.35, 0.25), (0.30, -0.40)]:
            sx, sy = room.room_uv_to_screen(u, v)
            u2, v2 = room.screen_to_room_uv(sx, sy)
            self.assertAlmostEqual(u, u2, places=3)
            self.assertAlmostEqual(v, v2, places=3)

    def test_clamp_position_respects_boundaries(self):
        """Oda dışına taşan aşırı koordinatların zemin UV sınırları [-0.5, 0.5] içine kırpıldığını doğrular."""
        room = VirtualRoom()
        cx, cy = room.clamp_position(-5000, -5000)
        u, v = room.screen_to_room_uv(cx, cy)
        self.assertGreaterEqual(u, -0.50)
        self.assertLessEqual(u, 0.50)
        self.assertGreaterEqual(v, -0.50)
        self.assertLessEqual(v, 0.50)

    def test_clamp_position_preserves_hand_horizontal_alignment_along_walls(self):
        """Arka duvarlara sürüklenen mobilyanın oda içinde kalırken elin yatay hizasından sapmadığını doğrular."""
        room = VirtualRoom()
        # El sol arka (pencere) duvarın üzerinde gezdirilirken mobilya yatayda elin altında kalmalı (200px sağa kaçmamalı)
        for hand_x in (280.0, 420.0, 560.0):
            sx, sy = room.clamp_position(hand_x, 300.0, ground_offset_y=35.0)
            self.assertLess(abs(sx - hand_x), 30.0)
            u, v = room.screen_to_room_uv(sx, sy + 35.0)
            self.assertGreaterEqual(u, -0.45)
            self.assertLessEqual(u, 0.45)
            self.assertGreaterEqual(v, -0.45)
            self.assertLessEqual(v, 0.45)

        # El sağ arka (kapı) duvarın üzerinde gezdirilirken de yatay hiza korunmalı
        for hand_x in (820.0, 960.0):
            sx, sy = room.clamp_position(hand_x, 320.0, ground_offset_y=35.0)
            self.assertLess(abs(sx - hand_x), 30.0)

    def test_screen_to_wall_mount_covers_both_back_walls(self):
        """Sol ve sağ arka duvarlara yapılan montaj hesabının geçerli yükseklik ve farklı yön açısı ürettiğini doğrular."""
        room = VirtualRoom()
        _, _, elev_l, rot_l, _, _, _, h_l = room.screen_to_wall_mount(460, 290, item_scale=80.0)
        _, _, elev_r, rot_r, _, _, _, h_r = room.screen_to_wall_mount(820, 290, item_scale=80.0)
        self.assertGreater(elev_l, 20.0)
        self.assertGreater(elev_r, 20.0)
        self.assertGreater(h_l, 0)
        self.assertGreater(h_r, 0)
        self.assertNotEqual(rot_l, rot_r)

    def test_studio_canvas_shape(self):
        """Oda stüdyo tuvalinin istenen 1280x720 RGB boyutunda üretildiğini doğrular."""
        room = VirtualRoom()
        studio = room.get_studio_canvas(1280, 720)
        self.assertEqual(studio.shape, (720, 1280, 3))

    def test_door_and_window_obstructions(self):
        """Yüksek gardırobun kapı/pencere önünde engel uyarısı verdiğini, alçak kanepenin pencere altında izinli olduğunu doğrular."""
        room = VirtualRoom()
        # Kapı bölgesinde yüksek gardırop kapı engel uyarısı üretmeli
        door = room.get_door_uv_zone()
        dx_p, dy_p = room.room_uv_to_screen(
            0.5 * (door["u_min"] + door["u_max"]),
            0.5 * (door["v_min"] + door["v_max"]),
        )
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        self.assertEqual(room.check_item_architectural_obstruction(wardrobe), "KAPI ÖNÜ ENGELLİ!")

        # Pencere bölgesinde yüksek gardırop uyarırken alçak kanepe pencereyi kapatmamalı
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

    def test_all_six_room_presets_render_uniquely_and_calibrate_metrics(self):
        """6 standart oda profilinin benzersiz çizildiğini, dönüşümlerinin geçerli olduğunu ve ölçek kalibrasyonunu doğrular."""
        presets = VirtualRoom.get_presets()
        self.assertEqual(
            [p["id"] for p in presets],
            ["standart", "orta_salon", "yatak_odasi", "calisma_odasi", "mutfak", "banyo"],
        )

        canvases = {}
        for p in presets:
            room = VirtualRoom(room_id=p["id"])
            self.assertEqual(room.room_id, p["id"])
            canvas = room.get_studio_canvas(1280, 720)
            self.assertEqual(canvas.shape, (720, 1280, 3))
            canvases[p["id"]] = canvas

            # Her odada 3B <-> 2B dönüşüm çift yönlü ve kapı/pencere bölgeleri geçerli olmalı
            sx, sy = room.room_uv_to_screen(0.15, -0.20)
            u2, v2 = room.screen_to_room_uv(sx, sy)
            self.assertAlmostEqual(u2, 0.15, places=3)
            self.assertAlmostEqual(v2, -0.20, places=3)

            door = room.get_door_uv_zone()
            win = room.get_window_uv_zone()
            self.assertLess(door["v_min"], door["v_max"])
            self.assertLess(win["u_min"], win["u_max"])
            self.assertLess(win["sill_ratio"], win["top_ratio"])

        # Küçük odalar (banyo/çalışma) varsayılan büyük salondan daha yüksek piksel/metre oranına sahip olmalı
        default_room = VirtualRoom("standart")
        bath_room = VirtualRoom("banyo")
        self.assertGreater(bath_room.get_px_per_meter(), default_room.get_px_per_meter())
        self.assertGreater(bath_room.get_furniture_scale_factor(), 1.0)
        self.assertAlmostEqual(default_room.get_furniture_scale_factor(), 1.0, places=3)

        # Her oda görsel olarak birbirinden farklı olmalı
        self.assertGreater(float(abs(canvases["standart"].astype(int) - canvases["mutfak"].astype(int)).mean()), 3.0)
        self.assertGreater(float(abs(canvases["yatak_odasi"].astype(int) - canvases["banyo"].astype(int)).mean()), 3.0)
        self.assertGreater(float(abs(canvases["orta_salon"].astype(int) - canvases["calisma_odasi"].astype(int)).mean()), 3.0)


if __name__ == "__main__":
    unittest.main()
