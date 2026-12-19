"""El etkileşimi, jest tanıma, çekmece, fizik hizalama ve stüdyo kontrolcü testleri.

Hava faresi yumuşatma, bekleme (dwell) zamanlayıcısı, çimdik histerezisi, alt mobilya
çekmecesi, sağ/sol el kontrol kuralları, masaüstü/duvar fiziği, kilit/geri alma ve
oda seçici entegrasyon senaryolarını doğrular.
"""

import os
import tempfile
import time
import unittest
import numpy as np

from src.controller import StudioController
from src.cursor import AirCursor
from src.drawer import FurnitureDrawer
from src.furniture import FurnitureItem
from src.gesture import DwellTimer
from src.hand_tracker import HandTracker
from src.physics import (
    compute_left_hand_anchor_transform,
    compute_smart_alignment,
    update_scene_physics,
)
from src.room import VirtualRoom
from src.room_selector import RoomSelector
from src.trash import TrashCan
from src.ui import UIOverlay


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODELS_DIR = os.path.join(ASSETS_DIR, "models")


def _make_hand(cx, cy, tip_dist=12.0):
    """Testler için 21 noktalı sentetik el iskeleti oluşturur.

    Avuç merkezi (cx, cy) çevresinde konumlanır; başparmak (4) ile işaret parmağı (8)
    uçları arasına tip_dist piksel yatay aralık verilerek çimdik veya açık el simüle edilir.
    """
    lm = [(cx, cy + 50, 0.0)] * 21
    lm[0] = (cx, cy + 60, 0.0)
    lm[5] = (cx - 18, cy, 0.0)
    lm[9] = (cx, cy - 5, 0.0)
    lm[17] = (cx + 22, cy + 5, 0.0)
    lm[4] = (cx - 6, cy - 25, 0.0)
    lm[8] = (cx - 6 + tip_dist, cy - 25, 0.0)
    return lm


class TestInteraction(unittest.TestCase):
    """El takibi, kullanıcı arayüzü, fizik motoru ve StudioController etkileşim testleri."""

    def test_one_euro_cursor_smoothing(self):
        """AirCursor One-Euro filtresinin ilk noktayı koruyup sonraki sıçramayı yumuşattığını doğrular."""
        cursor = AirCursor()
        p1 = cursor.update((500, 400))
        self.assertEqual(p1, (500, 400))
        p2 = cursor.update((540, 420))
        self.assertIsNotNone(p2)
        self.assertGreaterEqual(p2[0], 500)
        self.assertLessEqual(p2[0], 540)

    def test_dwell_timer_triggers_and_resets_on_drift(self):
        """DwellTimer'ın hedef süre dolunca tetiklendiğini, imleç fazla kayınca ise sıfırlandığını doğrular."""
        timer = DwellTimer(target_time=0.05, max_drift_px=20)
        prog, trig = timer.update((100, 100), "BTN")
        self.assertFalse(trig)
        self.assertEqual(prog, 0.0)
        time.sleep(0.06)
        prog, trig = timer.update((105, 102), "BTN")
        self.assertTrue(trig)
        self.assertEqual(prog, 1.0)
        prog, trig = timer.update((200, 200), "BTN")
        self.assertFalse(trig)
        self.assertEqual(prog, 0.0)

    def test_hand_tracker_pinch_hysteresis(self):
        """Çimdik eşiğinde histerezis sayesinde bırakma eşiğinin tutma eşiğinden daha toleranslı olduğunu doğrular."""
        lm = [(0, 0, 0.0)] * 21
        lm[4] = (100, 100, 0.0)
        lm[8] = (145, 100, 0.0)
        is_pinch_off, _, _, dist = HandTracker.get_pinch(lm, threshold_px=42, was_pinching=False)
        self.assertFalse(is_pinch_off)
        self.assertAlmostEqual(dist, 45.0, places=2)
        is_pinch_on, _, _, _ = HandTracker.get_pinch(lm, threshold_px=42, was_pinching=True)
        self.assertTrue(is_pinch_on)

    def test_drawer_pagination_and_trash_hit(self):
        """Çekmece ileri/geri sayfalama kaydırmasını ve çöp kutusu isabet alanını doğrular."""
        drawer = FurnitureDrawer(assets_dir=ASSETS_DIR, screen_w=1280, screen_h=720)
        drawer.open()
        drawer.page_next()
        self.assertGreater(drawer.target_scroll_x, 0.0)
        drawer.page_prev()
        self.assertEqual(drawer.target_scroll_x, 0.0)

        trash = TrashCan(center=(170, 642))
        self.assertTrue(trash.contains_point((170, 642)))
        self.assertFalse(trash.contains_point((640, 164)))
        self.assertFalse(trash.contains_point((640, 440)))

    def test_drawer_side_zones_scroll_and_keep_cards_clear(self):
        """Çekmecenin sağ/sol kenar bölgelerinin kart seçmeden kaydırma yaptığını ve orta alanda seçimin açıldığını doğrular."""
        drawer = FurnitureDrawer(assets_dir=ASSETS_DIR, screen_w=1280, screen_h=720)
        drawer.open()
        drawer.current_height = float(drawer.max_height)

        # 1. Sağ boş alana parmak gelince çubuk sağa kaymalı ve kart seçilmemeli
        for _ in range(12):
            drawer.update_scroll((1235, 620))
        self.assertEqual(drawer.edge_scroll_dir, 1)
        self.assertGreater(drawer.target_scroll_x, 150.0)
        self.assertGreater(drawer.scroll_x, 100.0)
        self.assertIsNone(drawer.get_hovered_card((1235, 620)))

        # 2. Parmak orta alana dönünce kaydırma durmalı ve kart seçilebilmeli
        scrolled_pos = drawer.target_scroll_x
        drawer.update_scroll((640, 620))
        self.assertEqual(drawer.edge_scroll_dir, 0)
        self.assertEqual(drawer.target_scroll_x, scrolled_pos)
        self.assertIsNotNone(drawer.get_hovered_card((640, 620)))

        # 3. Sol boş alana parmak gelince çubuk sola kaymalı ve kart seçilmemeli
        for _ in range(12):
            drawer.update_scroll((45, 620))
        self.assertEqual(drawer.edge_scroll_dir, -1)
        self.assertLess(drawer.target_scroll_x, scrolled_pos - 100.0)
        self.assertIsNone(drawer.get_hovered_card((45, 620)))

        # 4. Sol/sağ boş bölgeler ve alt kaydırma çubuğu hatasız çizilmeli
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        drawer.draw(frame, cursor_pos=(1235, 620))
        self.assertGreater(int(frame[600:680, 10:100].sum()), 0)
        self.assertGreater(int(frame[600:680, 1180:1270].sum()), 0)
        self.assertGreater(int(frame[706:715, 200:1000].sum()), 0)

    def test_drawer_open_stays_stable_and_requires_deliberate_close(self):
        """Açık elle yukarı çekmece açma jestinin küçük el esnemelerinde kapanmadığını, belirgin aşağı hareketle kapandığını doğrular."""
        drawer = FurnitureDrawer(assets_dir=ASSETS_DIR, screen_w=1280, screen_h=720)
        open_fingers = {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}

        def make_flat_hand(wx, wy):
            """Avuç açık, parmakları yukarı bakan düz el konumunu üretir."""
            lm = [(wx, wy, 0.0)] * 21
            lm[0] = (wx, wy, 0.0)
            lm[9] = (wx, wy - 60.0, 0.0)
            for idx in (8, 12, 16, 20):
                lm[idx] = (wx, wy - 120.0, 0.0)
            return lm

        # 1. Doğal hızda yukarı kaldırma (~65px / 0.35sn) çekmeceyi rahatça açmalı
        t = 10.0
        for y in (465.0, 445.0, 420.0, 400.0):
            t += 0.08
            drawer.update_gesture(make_flat_hand(600.0, y), open_fingers, is_pinching=False, now=t)
        self.assertTrue(drawer.is_open)

        # 2. Açıldıktan hemen sonra el düz tutulurken hafifçe (~45px) aşağı esnese bile çekmece KAPANMAMALI
        for y in (405.0, 420.0, 435.0, 450.0):
            t += 0.05
            drawer.update_gesture(make_flat_hand(600.0, y), open_fingers, is_pinching=False, now=t)
        self.assertTrue(drawer.is_open)

        # 3. Bekleme süresi geçtikten sonra bile hafif (~45px) esneme kapatmamalı
        t += 1.0
        drawer._clear_vertical_history()
        for y in (400.0, 415.0, 430.0, 445.0):
            t += 0.06
            drawer.update_gesture(make_flat_hand(600.0, y), open_fingers, is_pinching=False, now=t)
        self.assertTrue(drawer.is_open)

        # 4. Belirgin aşağı indirme (~90px / 0.3sn) çekmeceyi rahatça kapatmalı
        t += 0.5
        drawer._clear_vertical_history()
        for y in (320.0, 350.0, 380.0, 410.0):
            t += 0.08
            drawer.update_gesture(make_flat_hand(600.0, y), open_fingers, is_pinching=False, now=t)
        self.assertFalse(drawer.is_open)

    def test_hand_only_toolbar_and_palette_buttons(self):
        """Palet menüsünde renk sıfırlama düğmesinin ve üst araç çubuğunda klavye kısayolsuz düğme listesinin çizildiğini doğrular."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        btns = UIOverlay.draw_palette_menu(frame, (640, 400))
        self.assertTrue(any(b.get("action") == "reset_color" for b in btns))

        tb_btns, _ = UIOverlay.draw_top_toolbar(frame)
        tb_ids = [b["id"] for b in tb_btns]
        self.assertEqual(
            tb_ids,
            ["delete_item", "clear_room", "undo", "redo", "save", "load", "snapshot"],
        )
        # Hiçbir üst çubuk etiketinde klavye kısayol parantezi olmamalı
        for b in tb_btns:
            self.assertNotIn("(", b["label"])

    def test_tabletop_elevation_stacking_on_tv_unit(self):
        """TV modelinin TV ünitesi üzerine bırakıldığında fizik motoru tarafından otomatik yükseltildiğini doğrular."""
        tv_unit = FurnitureItem("TV Ünitesi", os.path.join(MODELS_DIR, "cabinetTelevision.obj"), initial_pos=(640, 440), initial_scale=145.0)
        tv = FurnitureItem("Modern TV", os.path.join(MODELS_DIR, "televisionModern.obj"), initial_pos=(640, 440), initial_scale=108.0)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        tv_unit.render(frame)
        tv.render(frame)
        update_scene_physics([tv_unit, tv])
        self.assertGreater(tv.elevation_px, 10.0)
        self.assertEqual(tv_unit.elevation_px, 0.0)

    def test_wall_item_smart_alignment_mounts_on_wall(self):
        """Duvar saati ve TV'nin arka duvara monte edildiğini, laptop gibi masaüstü eşyaların ise duvara yapışmadığını doğrular."""
        room = VirtualRoom()
        clock = FurnitureItem("Duvar Saati", os.path.join(MODELS_DIR, "wallClock.obj"), initial_pos=(480, 270), initial_scale=72.0)
        wx, wy, guides = compute_smart_alignment(480, 270, clock, [clock], 1280, 720, room=room)
        self.assertGreater(clock.elevation_px, 30.0)
        self.assertTrue(any(g["type"] == "wall_3d" for g in guides))
        self.assertGreater(wx, 0)
        self.assertGreater(wy, 0)

        tv = FurnitureItem("Modern TV", os.path.join(MODELS_DIR, "televisionModern.obj"), initial_pos=(420, 240), initial_scale=108.0)
        tx, ty, tv_guides = compute_smart_alignment(420, 240, tv, [tv], 1280, 720, room=room)
        tv.pos[0], tv.pos[1] = tx, ty
        update_scene_physics([tv], room=room)
        self.assertTrue(tv.is_wall_item)
        self.assertGreater(tv.elevation_px, 30.0)
        self.assertTrue(any(g["type"] == "wall_3d" for g in tv_guides))

        # Laptop veya yastık arka duvar hizasına sürüklendiğinde yanlışlıkla tablo gibi duvara yapışmamalı
        laptop = FurnitureItem("Laptop", os.path.join(MODELS_DIR, "laptop.obj"), initial_pos=(420, 320), initial_scale=72.0)
        compute_smart_alignment(420, 320, laptop, [laptop], 1280, 720, room=room)
        self.assertFalse(laptop.is_wall_item)

    def test_anchor_transform_handles_slow_drag_and_diagonal_lift(self):
        """Sol el çapa dönüşümünün yavaş/çapraz yukarı sürüklemede SCALE, yatay sürüklemede ROTATE eksenine kilitlendiğini doğrular."""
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

        s_rot, r_rot, ax_rot = compute_left_hand_anchor_transform(
            total_dx=-112.0, total_dy_up=12.0, start_scale=135.0, start_rot=215.0, active_axis=None
        )
        self.assertEqual(ax_rot, "ROTATE")
        self.assertEqual(s_rot, 135.0)
        self.assertEqual(r_rot, 125.0)

    def test_left_hand_pinch_drag_release_and_clutching(self):
        """Sol el çimdikle ölçek büyütme, bırakınca değeri koruma ve kavrama-bırakma (clutching) ile tekrar büyütmeyi doğrular."""
        ctrl = StudioController(BASE_DIR)
        item = ctrl.scene_items[0]
        orig_scale = item.scale

        # 1. Çimdikle yukarı sürükleme eşyayı ölçekleme modunda büyütmeli
        for y in np.linspace(420, 300, 14):
            ctrl.process_left_hand(_make_hand(300, float(y), tip_dist=12.0), HandTracker)
        self.assertTrue(ctrl.is_scaling_mode)
        scaled_first = item.scale
        self.assertGreater(scaled_first, orig_scale + 70.0)

        # 2. Çimdik gevşerken ve parmaklar açılırken ulaşılan ölçek geri zıplamamalı
        ctrl.process_left_hand(_make_hand(300, 320.0, tip_dist=21.0), HandTracker)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)

        ctrl.process_left_hand(_make_hand(300, 320.0, tip_dist=60.0), HandTracker)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)
        time.sleep(0.10)
        ctrl.process_left_hand(_make_hand(300, 320.0, tip_dist=60.0), HandTracker)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)

        # 3. Açık elle aşağı inip yeniden çimdikle yukarı sürükleyince (clutching) ölçek artmaya devam etmeli
        time.sleep(0.30)
        for y in (370.0, 410.0, 430.0):
            ctrl.process_left_hand(_make_hand(300, y, tip_dist=60.0), HandTracker)
        self.assertAlmostEqual(item.scale, scaled_first, places=3)

        for y in np.linspace(430, 340, 12):
            ctrl.process_left_hand(_make_hand(300, float(y), tip_dist=12.0), HandTracker)
        self.assertGreater(item.scale, scaled_first + 40.0)

    def test_lowering_hand_and_rest_zone_ignore_accidental_pinch(self):
        """Sol el aşağı inerken, alt dinlenme bölgesindeyken veya çok kısa çimdikte ölçekleme modunun açılmadığını doğrular."""
        ctrl = StudioController(BASE_DIR)
        item = ctrl.scene_items[0]
        orig_scale = item.scale

        for y in range(260, 520, 22):
            ctrl.process_left_hand(_make_hand(300, float(y), tip_dist=12.0), HandTracker, frame_h=720)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertEqual(item.scale, orig_scale)

        for _ in range(6):
            ctrl.process_left_hand(_make_hand(300, 580.0, tip_dist=12.0), HandTracker, frame_h=720)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertEqual(item.scale, orig_scale)

        ctrl.process_left_hand(_make_hand(300, 380.0, tip_dist=12.0), HandTracker, frame_h=720)
        ctrl.process_left_hand(_make_hand(300, 380.0, tip_dist=12.0), HandTracker, frame_h=720)
        ctrl.process_left_hand(_make_hand(300, 380.0, tip_dist=50.0), HandTracker, frame_h=720)
        self.assertFalse(ctrl.is_scaling_mode)
        self.assertEqual(item.scale, orig_scale)

    def test_right_hand_pinch_grab_and_release(self):
        """Sağ elin adaptif çimdik mesafesiyle eşyayı tutup ikinci çimdikte bıraktığını, uzak elin yanlış tutmadığını doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        display = base_bg.copy()
        ctrl.render(display, None, None, (None, None), 60.0)

        item = ctrl.scene_items[0]
        cx, cy = int(item.pos[0]), int(item.pos[1])

        # Uzak el (palm_sz ~62px) parmaklar 30px açıkken yanlışlıkla eşyayı TUTMAMALI
        far_relaxed = _make_hand(cx + 6, cy + 25, tip_dist=30.0)
        far_relaxed[8] = (cx, cy, 0.0)
        far_relaxed[4] = (cx - 30, cy, 0.0)
        ctrl.process_pointer(far_relaxed, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(far_relaxed, None, HandTracker, base_bg, 1280, 720)
        self.assertIsNone(ctrl.held_item)

        # Normal kamera mesafesindeki el (palm_sz ~125px) 30px çimdik mesafesinde 2 karede eşyayı tutmalı
        ctrl.process_pointer(None, None, HandTracker, base_bg, 1280, 720)
        right_pinch = _make_hand(cx + 6, cy + 25, tip_dist=30.0)
        right_pinch[0] = (cx + 6, cy + 150, 0.0)
        right_pinch[5] = (cx - 28, cy + 25, 0.0)
        right_pinch[9] = (cx + 6, cy + 20, 0.0)
        right_pinch[17] = (cx + 38, cy + 30, 0.0)
        right_pinch[8] = (cx, cy, 0.0)
        right_pinch[4] = (cx - 30, cy, 0.0)
        ctrl.process_pointer(right_pinch, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(right_pinch, None, HandTracker, base_bg, 1280, 720)
        self.assertIs(ctrl.held_item, item)

        # İkinci çimdikte eşyayı bırakmalı
        right_open = list(right_pinch)
        right_open[4] = (cx - 80, cy, 0.0)
        ctrl.process_pointer(right_open, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(right_pinch, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(right_pinch, None, HandTracker, base_bg, 1280, 720)
        self.assertIsNone(ctrl.held_item)

    def test_casual_hand_sweep_and_flat_profile_hand_do_not_accidental_grab(self):
        """El hızlıca gezdirilirken veya düz el yandan (profil) göründüğünde yanlışlıkla eşya tutulmadığını doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        display = base_bg.copy()
        ctrl.render(display, None, None, (None, None), 60.0)

        item = ctrl.scene_items[0]
        cx, cy = int(item.pos[0]), int(item.pos[1])

        # 1. Orta hızda (18 px/kare) el gezdirirken parmaklar yakın görünse bile eşyayı yanlışlıkla tutmamalı
        for x in (cx - 36, cx - 18, cx, cx + 18, cx + 36):
            sweeping = _make_hand(float(x), float(cy + 25), tip_dist=10.0)
            sweeping[8] = (int(x), cy, 0.0)
            sweeping[4] = (int(x) - 10, cy, 0.0)
            ctrl.process_pointer(sweeping, None, HandTracker, base_bg, 1280, 720)
        self.assertIsNone(ctrl.held_item)

        # 2. Düz açık el yan (profil) döndüğünde 2B başparmak-işaret çakışsa bile çimdik sayılmamalı
        flat_profile = _make_hand(cx, cy + 25, tip_dist=8.0)
        flat_profile[0] = (cx, cy + 120, 0.0)
        flat_profile[8] = (cx, cy, 0.0)
        flat_profile[12] = (cx + 6, cy - 4, 0.0)
        flat_profile[16] = (cx + 10, cy + 2, 0.0)
        flat_profile[4] = (cx - 8, cy + 4, 0.0)
        is_p, _, _, _ = HandTracker.get_pinch(flat_profile, adaptive=True, was_pinching=False)
        self.assertFalse(is_p)

    def test_pinch_dip_stabilization_and_mid_drag_dropout_resilience(self):
        """Çimdik sırasında parmak bükülmesinde imlecin sabit kalmasını, tek kare el kaybına dayanıklılığı ve bırakmayı doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        display = base_bg.copy()
        ctrl.render(display, None, None, (None, None), 60.0)

        item = ctrl.scene_items[0]
        cx, cy = int(item.pos[0]), int(item.pos[1])

        # Açık elle hedef üzerine nişan al
        aim_hand = _make_hand(cx, cy + 35, tip_dist=55.0)
        aim_hand[0] = (cx, cy + 135, 0.0)
        aim_hand[8] = (cx, cy, 0.0)
        aim_hand[4] = (cx - 20, cy + 50, 0.0)
        ctrl.process_pointer(aim_hand, None, HandTracker, base_bg, 1280, 720)

        # Avuç sabitken işaret parmağı çimdik için 45px aşağı büküldüğünde imleç hedeften kaymamalı
        closing_hand = list(aim_hand)
        closing_hand[8] = (cx, cy + 45, 0.0)
        closing_hand[4] = (cx - 12, cy + 45, 0.0)
        ctrl.process_pointer(closing_hand, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(closing_hand, None, HandTracker, base_bg, 1280, 720)
        self.assertIs(ctrl.held_item, item)
        self.assertLess(abs(ctrl.cursor_pos[1] - cy), 12)

        # Sürükleme ortasında 1 karelik el kaybı (None) eşyayı düşürmemeli
        drag_hand = _make_hand(cx + 70, cy + 35, tip_dist=12.0)
        drag_hand[0] = (cx + 70, cy + 135, 0.0)
        drag_hand[8] = (cx + 70, cy + 45, 0.0)
        drag_hand[4] = (cx + 58, cy + 45, 0.0)
        ctrl.process_pointer(drag_hand, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(None, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(drag_hand, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(drag_hand, None, HandTracker, base_bg, 1280, 720)
        self.assertIs(ctrl.held_item, item)

        # Kısa sürede bile sürükleyip parmakları tamamen açınca eşya yapışılı kalmayıp bırakılmalı
        release_hand = list(drag_hand)
        release_hand[4] = (cx - 20, cy + 45, 0.0)
        ctrl.process_pointer(release_hand, None, HandTracker, base_bg, 1280, 720)
        self.assertIsNone(ctrl.held_item)

    def test_right_hand_grabs_chair_in_front_of_table_instead_of_table(self):
        """Masanın önünde duran sandalyenin 3B derinlik seçimi sayesinde masa yerine öncelikli tutulduğunu doğrular."""
        ctrl = StudioController(BASE_DIR)
        table = FurnitureItem("Masa", os.path.join(MODELS_DIR, "table.obj"), initial_pos=(640, 450), initial_scale=138.0)
        chair = FurnitureItem("Sandalye", os.path.join(MODELS_DIR, "chair.obj"), initial_pos=(655, 432), initial_scale=122.0)
        ctrl.scene_items = [table, chair]

        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        display = base_bg.copy()
        ctrl.render(display, None, None, (None, None), 60.0)

        # Sandalyenin merkezi Masanın 2B bounding_box'ı içinde ve chair.pos[1] < table.pos[1] olmasına rağmen Sandalye tutulmalı
        cx, cy = 655, 432
        right_pinch = _make_hand(cx + 6, cy + 25, tip_dist=28.0)
        right_pinch[0] = (cx + 6, cy + 150, 0.0)
        right_pinch[5] = (cx - 28, cy + 25, 0.0)
        right_pinch[9] = (cx + 6, cy + 20, 0.0)
        right_pinch[17] = (cx + 38, cy + 30, 0.0)
        right_pinch[8] = (cx, cy, 0.0)
        right_pinch[4] = (cx - 28, cy, 0.0)

        ctrl.process_pointer(right_pinch, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(right_pinch, None, HandTracker, base_bg, 1280, 720)
        self.assertIs(ctrl.held_item, chair)

    def test_live_camera_ergonomic_left_corner_reach(self):
        """Canlı kamera modunda sağ elin ergonomik yeniden eşleme ile ekranın en sol kenarına (x=0) erişebildiğini doğrular."""
        class LiveTrackerStub:
            """Gerçek HandTracker örneğini taklit eden hafif sahte izleyici."""
            get_fingers_up = staticmethod(HandTracker.get_fingers_up)
            get_pinch = staticmethod(HandTracker.get_pinch)
            get_stable_palm_anchor = staticmethod(HandTracker.get_stable_palm_anchor)
            get_hand_depth_size = staticmethod(HandTracker.get_hand_depth_size)

        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        tracker_inst = LiveTrackerStub()

        # Sağ el kamera kadrajında göğsün soluna (~x=200px, %15.6) geldiğinde ekranın en sol köşesine (x=0) dayanmalı
        left_reach_hand = _make_hand(230.0, 360.0, tip_dist=65.0)
        left_reach_hand[8] = (200, 320, 0.0)
        left_reach_hand[4] = (265, 355, 0.0)
        ctrl.process_pointer(left_reach_hand, None, tracker_inst, base_bg, 1280, 720)
        self.assertEqual(ctrl.cursor_pos[0], 0)

    def test_place_books_on_table_at_visual_cursor_and_carry_with_table(self):
        """Kitabın masa üst tablasına görsel imleçten yerleştirilip masa taşınırken onunla birlikte hareket ettiğini doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        table = FurnitureItem("Yemek Masası", os.path.join(MODELS_DIR, "table.obj"), initial_pos=(640, 460), initial_scale=138.0)
        books = FurnitureItem("Kitap Grubu", os.path.join(MODELS_DIR, "books.obj"), initial_pos=(480, 520), initial_scale=52.0)
        ctrl.scene_items = [table, books]
        ctrl.render(base_bg.copy(), None, None, (None, None), 60.0)

        # 1. İmleç doğrudan masanın ekranda görünen üst tablasının ortasına getirildiğinde kitap masaya tam oturmalı
        tx1, ty1, tx2, ty2 = table.get_top_surface_rect()
        tcx, tcy = int(0.5 * (tx1 + tx2)), int(0.5 * (ty1 + ty2))
        ctrl.held_item = books
        ctrl.offset_x = ctrl.offset_y = 0.0
        ctrl.cursor_pos = (tcx, tcy)
        ctrl._move_held_item(1280, 720)
        ctrl.release_held_item(allow_trash=False, cursor_pt=(tcx, tcy))
        update_scene_physics(ctrl.scene_items, room=ctrl.room)

        self.assertGreater(books.elevation_px, 40.0)
        vis_bottom_y = (books.pos[1] - books.elevation_px) + books.get_ground_offset_y()
        self.assertGreaterEqual(vis_bottom_y, ty1)
        self.assertLessEqual(vis_bottom_y, ty2)

        # 2. Masa tutulduğunda ve sürüklendiğinde üzerindeki kitap da masayla birlikte taşınmalı
        time.sleep(0.50)
        table_grab_pt = (int(tx1 + 10), int(tcy + 4))
        grab_hand = _make_hand(table_grab_pt[0] + 6, table_grab_pt[1] + 25, tip_dist=28.0)
        grab_hand[0] = (table_grab_pt[0] + 6, table_grab_pt[1] + 150, 0.0)
        grab_hand[5] = (table_grab_pt[0] - 28, table_grab_pt[1] + 25, 0.0)
        grab_hand[9] = (table_grab_pt[0] + 6, table_grab_pt[1] + 20, 0.0)
        grab_hand[17] = (table_grab_pt[0] + 38, table_grab_pt[1] + 30, 0.0)
        grab_hand[8] = (table_grab_pt[0], table_grab_pt[1], 0.0)
        grab_hand[4] = (table_grab_pt[0] - 28, table_grab_pt[1], 0.0)
        ctrl.process_pointer(grab_hand, None, HandTracker, base_bg, 1280, 720)
        ctrl.process_pointer(grab_hand, None, HandTracker, base_bg, 1280, 720)
        self.assertIs(ctrl.held_item, table)

        rel_book_x = float(books.pos[0] - table.pos[0])
        rel_book_y = float(books.pos[1] - table.pos[1])
        old_table_x = float(table.pos[0])
        ctrl.cursor_pos = (table_grab_pt[0] - 80, table_grab_pt[1])
        ctrl._move_held_item(1280, 720)
        self.assertLess(float(table.pos[0]), old_table_x - 70.0)
        self.assertAlmostEqual(float(books.pos[0] - table.pos[0]), rel_book_x, places=3)
        self.assertAlmostEqual(float(books.pos[1] - table.pos[1]), rel_book_y, places=3)

    def test_left_hand_targets_computer_on_table_instead_of_table_or_distant_item(self):
        """Sol elin masa üzerindeki bilgisayarı hedeflerken alttaki masaya veya uzaktaki menü eşyasına kaymadığını doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        far_chair = ctrl.scene_items[0]
        far_chair.pos[:] = (960.0, 510.0)
        desk = FurnitureItem("Çalışma Masası", os.path.join(MODELS_DIR, "desk.obj"), initial_pos=(420, 455), initial_scale=138.0)
        laptop = FurnitureItem("Dizüstü Bilgisayar", os.path.join(MODELS_DIR, "laptop.obj"), initial_pos=(420, 420), initial_scale=68.0)
        ctrl.scene_items = [far_chair, desk, laptop]

        # Laptop'u masanın üstüne yerleştir, ardından active_menu_item'ı uzaktaki koltukta bırak
        ctrl.held_item = laptop
        ctrl.offset_x = ctrl.offset_y = 0.0
        tx1, ty1, tx2, ty2 = desk.get_top_surface_rect()
        ctrl.cursor_pos = (int(0.5 * (tx1 + tx2)), int(0.5 * (ty1 + ty2)))
        ctrl._move_held_item(1280, 720)
        ctrl.release_held_item(allow_trash=False, cursor_pt=ctrl.cursor_pos)
        ctrl.active_menu_item = far_chair
        ctrl.render(base_bg.copy(), None, None, (None, None), 60.0)

        vcx = int(laptop.pos[0])
        vcy = int(laptop.pos[1] - laptop.elevation_px)

        # 1. Sol el bilgisayarın hemen yanında (+20px, masa tablası üzerinde) veya tam üstündeyken Bilgisayar'ı hedeflemeli
        open_left = _make_hand(vcx + 20, vcy + 35, tip_dist=60.0)
        open_left[0] = (vcx + 20, vcy + 135, 0.0)
        open_left[8] = (vcx + 20, vcy + 4, 0.0)
        open_left[4] = (vcx + 65, vcy + 45, 0.0)
        ctrl.process_left_hand(open_left, HandTracker, frame_h=720)
        self.assertIs(ctrl.target_scale_item, laptop)

        # 2. Sol el çimdik yaparken işaret parmağı 42px aşağı bükülse bile Masaya kaymayıp Bilgisayar'ı kilitlemeli
        pinch_left = list(open_left)
        pinch_left[8] = (vcx + 20, vcy + 46, 0.0)
        pinch_left[4] = (vcx + 32, vcy + 46, 0.0)
        for _ in range(3):
            ctrl.process_left_hand(pinch_left, HandTracker, frame_h=720)
        self.assertTrue(ctrl.is_scaling_mode)
        self.assertIs(ctrl.left_locked_item, laptop)

    def test_fast_hand_lift_over_item_does_not_accidental_grab(self):
        """Eşya üzerinden hızla yukarı kaldırılan elde anlık çimdik görünse bile tutma yapılmadığını doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        display = base_bg.copy()
        ctrl.render(display, None, None, (None, None), 60.0)

        item = ctrl.scene_items[0]
        cx, cy = int(item.pos[0]), int(item.pos[1])
        # El hızla yukarı kalkarken başparmak-işaret mesafesi anlık kısalırsa bile eşyayı tutmamalı
        for y in (cy + 90, cy + 55, cy + 20, cy - 15, cy - 50):
            moving_hand = _make_hand(cx, float(y), tip_dist=10.0)
            moving_hand[8] = (cx, float(y), 0.0)
            moving_hand[4] = (cx - 10, float(y), 0.0)
            ctrl.process_pointer(moving_hand, None, HandTracker, base_bg, 1280, 720)
        self.assertIsNone(ctrl.held_item)

    def test_physics_updates_architectural_obstruction_flag(self):
        """Fizik güncellemesinin kapı önüne konulan gardırop üzerinde mimari engel uyarısını işaretlediğini doğrular."""
        room = VirtualRoom()
        door = room.get_door_uv_zone()
        dx_p, dy_p = room.room_uv_to_screen(
            0.5 * (door["u_min"] + door["u_max"]),
            0.5 * (door["v_min"] + door["v_max"]),
        )
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        update_scene_physics([wardrobe], room=room)
        self.assertEqual(wardrobe.obstruction_warning, "KAPI ÖNÜ ENGELLİ!")

    def test_palette_menu_avoids_top_toolbar_for_high_items(self):
        """Yüksekteki eşyalar için açılan palet menüsünün üst araç çubuğunun üzerine taşmadığını doğrular."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        btns = UIOverlay.draw_palette_menu(frame, (500, 190))
        for b in btns:
            self.assertGreaterEqual(b["bbox"][1], 134)

    def test_controller_lock_guard_blocks_palette_and_delete(self):
        """Kilitli eşyanın palet döndürme/silme ve üst araç çubuğu silme komutlarına karşı korunduğunu doğrular."""
        ctrl = StudioController(BASE_DIR)
        item = ctrl.scene_items[0]
        orig_rot = item.rotation_y
        orig_color = item.custom_color

        ctrl.apply_palette_button({"action": "toggle_lock"})
        self.assertTrue(item.is_locked)

        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        ctrl.apply_palette_button({"action": "rotate"})
        ctrl.apply_palette_button({"action": "delete"})
        ctrl.trigger_toolbar_action("delete_item", base_bg)

        self.assertEqual(item.rotation_y, orig_rot)
        self.assertEqual(item.custom_color, orig_color)
        self.assertIn(item, ctrl.scene_items)

    def test_fresh_spawn_trashed_restores_on_undo(self):
        """Katalogdan yeni eklenip çöp kutusuna bırakılan eşyanın Geri Al (Undo) ile geri geldiğini doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        card = ctrl.drawer.catalog.all_items[0]
        ctrl.spawn_catalog_item(card, (600, 450))
        self.assertEqual(len(ctrl.scene_items), 2)

        ctrl.release_held_item(allow_trash=True, cursor_pt=ctrl.trash_can.center)
        self.assertEqual(len(ctrl.scene_items), 1)

        ctrl.trigger_toolbar_action("undo", base_bg)
        self.assertEqual(len(ctrl.scene_items), 2)

    def test_save_load_and_undo_restores_pre_load_scene(self):
        """Kaydet, temizle, yükle akışından sonra Geri Al'ın yükleme öncesi boş sahneyi geri getirdiğini doğrular."""
        ctrl = StudioController(BASE_DIR)
        base_bg = ctrl.room.get_studio_canvas(1280, 720)
        with tempfile.TemporaryDirectory() as tmp:
            ctrl.history.designs_dir = os.path.join(tmp, "designs")
            ctrl.history.default_save_path = os.path.join(ctrl.history.designs_dir, "kayitli_oda.json")
            ctrl.trigger_toolbar_action("save", base_bg)
            ctrl.trigger_toolbar_action("clear_room", base_bg)
            self.assertEqual(len(ctrl.scene_items), 0)

            ctrl.trigger_toolbar_action("load", base_bg)
            self.assertEqual(len(ctrl.scene_items), 1)

            ctrl.trigger_toolbar_action("undo", base_bg)
            self.assertEqual(len(ctrl.scene_items), 0)

    def test_render_pipeline_with_overlays_and_guides(self):
        """Hizalama kılavuzları, cetvel, sol el ölçekleme göstergesi ve engel uyarısı varken tam çizim hattının hatasız çalıştığını doğrular."""
        ctrl = StudioController(BASE_DIR)
        door = ctrl.room.get_door_uv_zone()
        dx_p, dy_p = ctrl.room.room_uv_to_screen(
            0.5 * (door["u_min"] + door["u_max"]),
            0.5 * (door["v_min"] + door["v_max"]),
        )
        wardrobe = FurnitureItem("Gardırop", os.path.join(MODELS_DIR, "bookcaseClosedDoors.obj"), initial_scale=150.0)
        wardrobe.pos[0] = dx_p
        wardrobe.pos[1] = dy_p - wardrobe.get_ground_offset_y()
        ctrl.scene_items.append(wardrobe)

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
        ctrl.render(display, None, None, (None, None), 60.0)
        self.assertEqual(display.shape, (720, 1280, 3))

    def test_room_selector_pinch_and_dwell_selection(self):
        """Oda seçicinin çimdik ve bekleme (dwell) ile oda seçtiğini, seçilen odanın kendi başlangıç eşyasıyla açıldığını doğrular."""
        selector = RoomSelector(base_dir=BASE_DIR, w=1280, h=720, startup_guard=False)
        self.assertEqual(len(selector.cards), 6)

        # Kart 3 (yatak_odasi) üzerinde çimdik ile seçim
        bed_card = next(c for c in selector.cards if c["id"] == "yatak_odasi")
        cx = 0.5 * (bed_card["bbox"][0] + bed_card["bbox"][2])
        cy = 0.5 * (bed_card["bbox"][1] + bed_card["bbox"][3])

        # İlk karede açık elle üzerine gel, sonra 2 kare çimdik yap
        open_hand = _make_hand(cx, cy + 25.0, tip_dist=70.0)
        self.assertIsNone(selector.update(open_hand, HandTracker))
        self.assertEqual(selector.hovered_card_id, "yatak_odasi")

        pinch_hand = _make_hand(cx, cy + 25.0, tip_dist=10.0)
        selector.update(pinch_hand, HandTracker)
        chosen = selector.update(pinch_hand, HandTracker)
        self.assertEqual(chosen, "yatak_odasi")

        # Dwell (bekleme) ile seçim (mutfak)
        selector2 = RoomSelector(base_dir=BASE_DIR, w=1280, h=720, startup_guard=False)
        selector2.dwell_timer.target_time = 0.05
        kitchen_card = next(c for c in selector2.cards if c["id"] == "mutfak")
        kx = 0.5 * (kitchen_card["bbox"][0] + kitchen_card["bbox"][2])
        ky = 0.5 * (kitchen_card["bbox"][1] + kitchen_card["bbox"][3])
        hand_k = _make_hand(kx, ky + 25.0, tip_dist=70.0)
        self.assertIsNone(selector2.update(hand_k, HandTracker))
        time.sleep(0.06)
        chosen2 = selector2.update(hand_k, HandTracker)
        self.assertEqual(chosen2, "mutfak")

        frame = selector2.render(fps=60.0)
        self.assertEqual(frame.shape, (720, 1280, 3))

        # Seçilen odayla kontrolcü başlatıldığında o odanın kendi tasarımı ve başlangıç eşyası açılmalı
        ctrl_bath = StudioController(BASE_DIR, room_id="banyo")
        self.assertEqual(ctrl_bath.room.room_id, "banyo")
        self.assertEqual(len(ctrl_bath.scene_items), 1)
        self.assertIn("Lavabo", ctrl_bath.scene_items[0].name)


if __name__ == "__main__":
    unittest.main()
