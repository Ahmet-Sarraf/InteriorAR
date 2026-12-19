"""Ev paketi yönetimi, ana sayfa, paket içi oda seçici ve stüdyo çıkış akışı testleri.

Birden fazla ev paketinin birbirinden izole saklanmasını, el hareketiyle paket/oda
seçimini, yanlışlıkla seçim korumalarını, çıkışta otomatik kaydetmeyi ve bozuk JSON
dosyalarında tutarlı durum bildirimini doğrular.
"""

import os
import tempfile
import time
import unittest
from src.controller import StudioController
from src.furniture import FurnitureItem
from src.hand_tracker import HandTracker
from src.home_screen import HomeScreen
from src.house_packages import HousePackageManager
from src.room import VirtualRoom
from src.room_selector import RoomSelector
from src.templates import SceneHistory


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "assets", "models")


def _make_hand(cx, cy, tip_dist=70.0):
    """Testler için 21 eklemli yapay el iskeleti üretir.

    İşaret parmağı ucu (cx, cy) noktasına, başparmak ucu ise yatayda tip_dist piksel
    uzağa yerleştirilerek açık el veya çimdik (pinch) durumları simüle edilir.
    """
    pts = [(float(cx), float(cy + 85.0), 0.0) for _ in range(21)]
    pts[0] = (float(cx), float(cy + 95.0), 0.0)
    pts[5] = (float(cx - 20.0), float(cy + 25.0), 0.0)
    pts[9] = (float(cx), float(cy + 20.0), 0.0)
    pts[17] = (float(cx + 35.0), float(cy + 30.0), 0.0)
    pts[6] = (float(cx - 10.0), float(cy + 10.0), 0.0)
    pts[10] = (float(cx + 15.0), float(cy + 35.0), 0.0)
    pts[12] = (float(cx + 15.0), float(cy + 65.0), 0.0)
    pts[14] = (float(cx + 28.0), float(cy + 40.0), 0.0)
    pts[16] = (float(cx + 28.0), float(cy + 68.0), 0.0)
    pts[18] = (float(cx + 40.0), float(cy + 45.0), 0.0)
    pts[20] = (float(cx + 40.0), float(cy + 70.0), 0.0)
    pts[8] = (float(cx), float(cy), 0.0)
    pts[4] = (float(cx - tip_dist), float(cy), 0.0)
    pts[3] = (float(cx - tip_dist - 15.0), float(cy + 10.0), 0.0)
    return pts


class TestHousePackages(unittest.TestCase):
    """Çoklu ev paketi yaşam döngüsü ve ekranlar arası geçiş testleri."""

    def test_package_creation_preserves_old_packages_and_isolates_rooms(self):
        """Yeni ev paketi açıldığında eski paket kayıtlarının korunduğunu ve oda dosyalarının izole kaldığını doğrular."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = HousePackageManager(tmp)
            self.assertEqual(mgr.list_packages(), [])

            pkg1 = mgr.create_package()
            self.assertEqual(pkg1["id"], "ev_001")
            self.assertEqual(pkg1["name"], "Ev Paketi 1")
            self.assertEqual(pkg1["total_rooms"], 6)
            self.assertEqual(pkg1["designed_count"], 0)

            # Paket 1 içinde mutfak ve yatak odasını tasarla ve kaydet
            desk = FurnitureItem("Çalışma Masası", os.path.join(MODELS_DIR, "desk.obj"), initial_pos=(600, 440), initial_scale=140.0)
            chair = FurnitureItem("Modern Berjer", os.path.join(MODELS_DIR, "chairModernCushion.obj"), initial_pos=(700, 460), initial_scale=130.0)
            h1_kitchen = SceneHistory(tmp, room_id="mutfak", package_id=pkg1["id"])
            h1_kitchen.save_to_disk([desk, chair], room=VirtualRoom("mutfak"))

            h1_bed = SceneHistory(tmp, room_id="yatak_odasi", package_id=pkg1["id"])
            h1_bed.save_to_disk([chair], room=VirtualRoom("yatak_odasi"))

            # Yeni paket oluşturulduğunda eski paket bozulmamalı, yeni paket 6 boş odayla başlamalı
            pkg2 = mgr.create_package()
            self.assertEqual(pkg2["id"], "ev_002")
            self.assertEqual(pkg2["name"], "Ev Paketi 2")
            self.assertEqual(pkg2["designed_count"], 0)

            pkg1_after = mgr.get_package(pkg1["id"])
            self.assertEqual(pkg1_after["designed_count"], 2)
            self.assertEqual(set(pkg1_after["designed_rooms"]), {"mutfak", "yatak_odasi"})
            self.assertEqual(pkg1_after["total_items"], 3)

            all_pkgs = mgr.list_packages()
            self.assertEqual(len(all_pkgs), 2)
            self.assertEqual({p["id"] for p in all_pkgs}, {"ev_001", "ev_002"})

            # Paket 1 mutfağı auto_load ile kayıtlı 2 eşyayı yüklemeli, Paket 2 mutfağı varsayılanla açılmalı
            ctrl1 = StudioController(BASE_DIR, room_id="mutfak", package_id=pkg1["id"], package_name=pkg1["name"], auto_load=False)
            ctrl1.history = SceneHistory(tmp, room_id="mutfak", package_id=pkg1["id"])
            loaded_p1 = ctrl1.history.load_from_disk(MODELS_DIR)
            self.assertEqual(len(loaded_p1), 2)

            h2_kitchen = SceneHistory(tmp, room_id="mutfak", package_id=pkg2["id"])
            self.assertIsNone(h2_kitchen.load_from_disk(MODELS_DIR))

    def test_home_screen_create_open_and_pagination(self):
        """Ana ekranda çimdikle yeni paket açmayı, bekleme (dwell) ile pakete girmeyi ve 6+ pakette sayfalamayı doğrular."""
        with tempfile.TemporaryDirectory() as tmp:
            home = HomeScreen(base_dir=tmp, w=1280, h=720, startup_guard=False)
            self.assertEqual(len(home.cards), 1)
            self.assertEqual(home.cards[0]["kind"], "create")

            # '+ Yeni Paket Oluştur' kartına çimdikle tıklayınca paket oluşturup açmalı
            bx1, by1, bx2, by2 = home.cards[0]["bbox"]
            cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            self.assertIsNone(home.update(_make_hand(cx, cy, tip_dist=70.0), HandTracker))
            self.assertEqual(home.hovered_target_id, HomeScreen.CREATE_ACTION_ID)

            pinch = _make_hand(cx, cy, tip_dist=10.0)
            home.update(pinch, HandTracker)
            evt = home.update(pinch, HandTracker)
            self.assertEqual(evt, ("OPEN_PACKAGE", "ev_001"))

            # Ana sayfada artık yeni oluşturulan paket görünmeli
            self.assertEqual(len(home.packages), 1)
            self.assertEqual(len(home.cards), 2)

            # Mevcut pakete dwell (bekleme) ile giriş
            home2 = HomeScreen(base_dir=tmp, w=1280, h=720, startup_guard=False)
            home2.dwell_timer.target_time = 0.05
            pkg_card = next(c for c in home2.cards if c["kind"] == "package")
            px, py = 0.5 * (pkg_card["bbox"][0] + pkg_card["bbox"][2]), 0.5 * (pkg_card["bbox"][1] + pkg_card["bbox"][3])
            open_h = _make_hand(px, py, tip_dist=70.0)
            self.assertIsNone(home2.update(open_h, HandTracker))
            time.sleep(0.06)
            evt2 = home2.update(open_h, HandTracker)
            self.assertEqual(evt2, ("OPEN_PACKAGE", "ev_001"))

            # 6+ paket oluşturulduğunda sayfalama butonları görünmeli ve hatasız çizilmeli
            for _ in range(6):
                home2.manager.create_package()
            home2.refresh(reset_guard=False)
            self.assertTrue(any(n["id"] == HomeScreen.PAGE_NEXT_ID for n in home2.nav_buttons))
            frame = home2.render(fps=60.0)
            self.assertEqual(frame.shape, (720, 1280, 3))

    def test_package_room_selector_back_button_and_saved_badges(self):
        """Paket içi oda seçicide kayıt rozetlerinin güncellenmesini ve geri butonunun dwell ile tetiklenmesini doğrular."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = HousePackageManager(tmp)
            pkg = mgr.create_package()

            sel = RoomSelector(
                base_dir=tmp,
                w=1280,
                h=720,
                startup_guard=False,
                package_id=pkg["id"],
                package_name=pkg["name"],
                show_back_button=True,
            )
            self.assertEqual(len(sel.cards), 6)
            self.assertIsNotNone(sel.back_button_bbox)
            self.assertFalse(any(c["has_saved"] for c in sel.cards))

            # Bir odayı kaydedip rozetleri yenile
            hist = SceneHistory(tmp, room_id="banyo", package_id=pkg["id"])
            sink = FurnitureItem("Banyo Lavabosu", os.path.join(MODELS_DIR, "bathroomSink.obj"), initial_pos=(640, 440), initial_scale=110.0)
            hist.save_to_disk([sink], room=VirtualRoom("banyo"))
            sel.refresh_saved_badges(reset_guard=False)
            bath_card = next(c for c in sel.cards if c["id"] == "banyo")
            self.assertTrue(bath_card["has_saved"])
            self.assertEqual(bath_card["saved_item_count"], 1)

            # Geri butonuna dwell ile tıklayınca BACK_ACTION dönmeli
            sel.dwell_timer.target_time = 0.05
            bx1, by1, bx2, by2 = sel.back_button_bbox
            bx, by = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            hand = _make_hand(bx, by, tip_dist=70.0)
            self.assertIsNone(sel.update(hand, HandTracker))
            self.assertEqual(sel.hovered_card_id, RoomSelector.BACK_ACTION)
            time.sleep(0.06)
            res = sel.update(hand, HandTracker)
            self.assertEqual(res, RoomSelector.BACK_ACTION)

            frame = sel.render(fps=60.0)
            self.assertEqual(frame.shape, (720, 1280, 3))

    def test_corrupt_room_save_is_reported_unsaved_consistently(self):
        """Bozuk oda JSON dosyasında HousePackageManager ve RoomSelector'ın tutarlı biçimde kayıtsız bildirdiğini doğrular."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = HousePackageManager(tmp)
            pkg = mgr.create_package()

            # Paketteki mutfak kayıt dosyasını geçersiz JSON içeriğiyle oluştur
            corrupt_path = SceneHistory.get_save_path(tmp, "mutfak", package_id=pkg["id"])
            os.makedirs(os.path.dirname(corrupt_path), exist_ok=True)
            with open(corrupt_path, "w", encoding="utf-8") as f:
                f.write("{bozuk_json_icerik")

            # Paket yöneticisi bozuk kaydı tasarlanmamış (0 eşya) olarak raporlamalı
            room_info = mgr.get_room_saved_info(pkg["id"], "mutfak")
            self.assertFalse(room_info["saved"])
            self.assertEqual(room_info["item_count"], 0)

            pkg_info = mgr.get_package(pkg["id"])
            self.assertEqual(pkg_info["designed_count"], 0)
            self.assertEqual(pkg_info["room_item_counts"]["mutfak"], 0)

            # Oda seçici kartı da aynı oda için kayıtsız ve 0 eşya göstermeli
            sel = RoomSelector(
                base_dir=tmp,
                w=1280,
                h=720,
                startup_guard=False,
                package_id=pkg["id"],
                package_name=pkg["name"],
                show_back_button=True,
            )
            kitchen_card = next(c for c in sel.cards if c["id"] == "mutfak")
            self.assertFalse(kitchen_card["has_saved"])
            self.assertEqual(kitchen_card["saved_item_count"], 0)

    def test_studio_exit_button_2s_dwell_auto_saves_and_exits(self):
        """Stüdyo çıkış butonunda çimdikle yanlış çıkışı engelleyip 2 sn bekleme ile otomatik kayıt ve çıkışı doğrular."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = HousePackageManager(tmp)
            pkg = mgr.create_package()

            ctrl = StudioController(BASE_DIR, room_id="calisma_odasi", package_id=pkg["id"], package_name=pkg["name"], auto_load=False)
            # Varsayılan çıkış bekleme süresi 2.0 sn olmalı
            self.assertAlmostEqual(ctrl.exit_dwell_timer.target_time, 2.0, places=2)

            # Test için geçici klasöre yönlendir ve bir ekstra eşya ekle
            ctrl.history = SceneHistory(tmp, room_id="calisma_odasi", package_id=pkg["id"])
            extra = FurnitureItem("Modern Berjer", os.path.join(MODELS_DIR, "chairModernCushion.obj"), initial_pos=(740, 450), initial_scale=125.0)
            ctrl.scene_items.append(extra)
            base_bg = ctrl.room.get_studio_canvas(1280, 720)

            ex1, ey1, ex2, ey2 = ctrl.exit_button_bbox
            ex, ey = 0.5 * (ex1 + ex2), 0.5 * (ey1 + ey2)

            # Çıkış butonunda çimdik yapmak hemen çıkarmamalı (yanlış çıkışı önler)
            pinch_h = _make_hand(ex, ey, tip_dist=10.0)
            for _ in range(3):
                ctrl.process_pointer(pinch_h, None, HandTracker, base_bg, 1280, 720)
            self.assertFalse(ctrl.exit_requested)

            # Açık elle 2 sn bekleme (testte hızlandırılmış eşikle) otomatik kaydedip çıkış istemeli
            ctrl.exit_dwell_timer.target_time = 0.06
            open_h = _make_hand(ex, ey, tip_dist=70.0)
            ctrl.process_pointer(open_h, None, HandTracker, base_bg, 1280, 720)
            self.assertTrue(ctrl.exit_hovered)
            self.assertFalse(ctrl.exit_requested)

            # Çıkış butonu hover durumundayken sahne çizimi hatasız çalışmalı
            display = base_bg.copy()
            ctrl.render(display, None, None, (None, None), 60.0)
            self.assertEqual(display.shape, (720, 1280, 3))

            time.sleep(0.07)
            ctrl.process_pointer(open_h, None, HandTracker, base_bg, 1280, 720)
            self.assertTrue(ctrl.exit_requested)
            self.assertTrue(SceneHistory.has_saved_design(tmp, "calisma_odasi", package_id=pkg["id"]))

            # Aynı paketin çalışma odasına tekrar girince otomatik kaydedilen 2 eşya geri yüklenmeli
            reloaded = SceneHistory(tmp, room_id="calisma_odasi", package_id=pkg["id"]).load_from_disk(MODELS_DIR)
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(mgr.get_package(pkg["id"])["designed_count"], 1)

    def test_selection_guards_prevent_instant_accidental_room_or_package_pick(self):
        """Menülerde hızlı el geçişi ve önceki ekrandan basılı gelen çimdikte anında yanlış seçim yapılmadığını doğrular."""
        with tempfile.TemporaryDirectory() as tmp:
            sel = RoomSelector(base_dir=tmp, w=1280, h=720, startup_guard=False)
            home = HomeScreen(base_dir=tmp, w=1280, h=720, startup_guard=False)
            self.assertGreaterEqual(sel.DWELL_SECONDS, 1.8)
            self.assertGreaterEqual(home.DWELL_SECONDS, 1.8)
            self.assertGreaterEqual(sel.STARTUP_GUARD_SECONDS, 0.9)

            # 1. Kart üzerine hızlıca el sürüklerken çimdik görünse bile hemen seçmemeli
            card = sel.cards[0]
            cx = 0.5 * (card["bbox"][0] + card["bbox"][2])
            cy = 0.5 * (card["bbox"][1] + card["bbox"][3])
            for step in range(4):
                moving_pinch = _make_hand(cx - 60.0 + step * 25.0, cy, tip_dist=10.0)
                self.assertIsNone(sel.update(moving_pinch, HandTracker))

            # 2. Önceki ekrandan çimdik basılı geçişte yeni ekranda hemen tetiklenmemeli
            sel2 = RoomSelector(base_dir=tmp, w=1280, h=720, startup_guard=False)
            sel2.was_pinching_prev = True
            held_pinch = _make_hand(cx, cy, tip_dist=10.0)
            for _ in range(5):
                self.assertIsNone(sel2.update(held_pinch, HandTracker))


if __name__ == "__main__":
    unittest.main()
