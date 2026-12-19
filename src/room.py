"""Sanal 3B stüdyo odası profilleri, mimari ayarları ve tuval önbelleği."""

from src.room_architecture import RoomArchitecture
from src.room_isometric import draw_isometric_studio
from src.room_projection import RoomProjection


# Her standart odanın 3B boyutlarını (w, d, h), fiziksel metre ölçülerini (w_m, d_m),
# zemin/duvar renk paletini, kapı-pencere mimarisini ve başlangıç mobilyasını tanımlayan profiller
ROOM_PRESETS = [
    {
        "id": "standart",
        "title": "Geniş Salon",
        "subtitle": "Açık meşe parke • Panoramik pencere",
        "badge": "VARSAYILAN",
        "size": {
            "id": "standart",
            "name": "Geniş Salon (6.5m x 5.5m)",
            "w": 5.6,
            "d": 5.4,
            "h": 2.15,
            "scale": 140.0,
            "cx": 640,
            "cy": 510,
            "w_m": 6.5,
            "d_m": 5.5,
        },
        "floor": {
            "id": "oak",
            "name": "Açık Meşe Parke",
            "base_bgr": (155, 190, 215),
            "joint_bgr": (125, 160, 185),
            "type": "parquet",
        },
        "wall": {
            "id": "ivory",
            "name": "Sıcak Fildişi",
            "left_bgr": (195, 205, 215),
            "right_bgr": (170, 180, 190),
            "top_bgr": (210, 220, 230),
        },
        "baseboard": {
            "height": 0.10,
            "z_bgr": (45, 48, 58),
            "x_bgr": (38, 41, 50),
            "border_bgr": (65, 70, 82),
        },
        "window": {
            "x1_ratio": 0.24,
            "x2_ratio": -0.18,
            "y1": 0.62,
            "y2_margin": 0.28,
            "mullions": 1,
            "style": "panoramic",
            "daylight": True,
        },
        "door": {
            "z_near": 0.38,
            "z_far": 1.35,
            "h_max": 1.78,
            "frame_bgr": (48, 52, 62),
            "leaf_bgr": (78, 92, 114),
        },
        "wall_style": None,
        "starter_item": ("Modern Berjer", "chairModernCushion.obj", 135.0),
    },
    {
        "id": "orta_salon",
        "title": "Orta Salon",
        "subtitle": "Bal meşe parke • Sıcak gri lambri",
        "badge": None,
        "size": {
            "id": "orta_salon",
            "name": "Orta Salon (4.8m x 4.2m)",
            "w": 4.6,
            "d": 4.3,
            "h": 2.08,
            "scale": 148.0,
            "cx": 640,
            "cy": 506,
            "w_m": 4.8,
            "d_m": 4.2,
        },
        "floor": {
            "id": "honey_oak",
            "name": "Bal Meşe Parke",
            "base_bgr": (118, 162, 202),
            "joint_bgr": (92, 132, 170),
            "type": "parquet",
        },
        "wall": {
            "id": "warm_grey",
            "name": "İskandinav Sıcak Gri",
            "left_bgr": (184, 188, 194),
            "right_bgr": (158, 163, 171),
            "top_bgr": (200, 204, 210),
        },
        "baseboard": {
            "height": 0.10,
            "z_bgr": (222, 226, 230),
            "x_bgr": (198, 203, 209),
            "border_bgr": (156, 162, 170),
        },
        "window": {
            "x1_ratio": 0.25,
            "x2_ratio": -0.17,
            "y1": 0.68,
            "y2_margin": 0.28,
            "mullions": 1,
            "style": "panoramic",
            "daylight": True,
        },
        "door": {
            "z_near": 0.32,
            "z_far": 1.20,
            "h_max": 1.74,
            "frame_bgr": (56, 60, 68),
            "leaf_bgr": (92, 110, 134),
        },
        "wall_style": "wainscoting",
        "starter_item": ("Üçlü Kanepe", "loungeSofa.obj", 155.0),
    },
    {
        "id": "yatak_odasi",
        "title": "Yatak Odası",
        "subtitle": "Koyu ceviz parke • Adaçayı & ahşap panel",
        "badge": None,
        "size": {
            "id": "yatak_odasi",
            "name": "Yatak Odası (4.0m x 3.6m)",
            "w": 4.15,
            "d": 3.85,
            "h": 2.02,
            "scale": 154.0,
            "cx": 640,
            "cy": 502,
            "w_m": 4.0,
            "d_m": 3.6,
        },
        "floor": {
            "id": "walnut",
            "name": "Koyu Ceviz Parke",
            "base_bgr": (68, 88, 118),
            "joint_bgr": (46, 62, 86),
            "type": "parquet",
        },
        "wall": {
            "id": "sage",
            "name": "Adaçayı Yeşili & Krem",
            "left_bgr": (156, 178, 160),
            "right_bgr": (184, 192, 196),
            "top_bgr": (176, 194, 180),
        },
        "baseboard": {
            "height": 0.09,
            "z_bgr": (216, 220, 222),
            "x_bgr": (196, 200, 204),
            "border_bgr": (152, 160, 164),
        },
        "window": {
            "x1_ratio": 0.30,
            "x2_ratio": -0.05,
            "y1": 0.72,
            "y2_margin": 0.28,
            "mullions": 1,
            "style": "curtained",
            "daylight": True,
        },
        "door": {
            "z_near": 0.28,
            "z_far": 1.10,
            "h_max": 1.70,
            "frame_bgr": (60, 64, 72),
            "leaf_bgr": (104, 122, 146),
        },
        "wall_style": "headboard_panel",
        "starter_item": ("Çift Kişilik Yatak", "bedDouble.obj", 165.0),
    },
    {
        "id": "calisma_odasi",
        "title": "Çalışma Odası",
        "subtitle": "Mimari beton • Gece mavisi aksan duvar",
        "badge": None,
        "size": {
            "id": "calisma_odasi",
            "name": "Çalışma Odası (3.4m x 3.0m)",
            "w": 3.65,
            "d": 3.45,
            "h": 1.98,
            "scale": 158.0,
            "cx": 640,
            "cy": 500,
            "w_m": 3.4,
            "d_m": 3.0,
        },
        "floor": {
            "id": "concrete",
            "name": "Modern Mimari Beton",
            "base_bgr": (116, 122, 130),
            "joint_bgr": (90, 96, 104),
            "type": "slabs",
        },
        "wall": {
            "id": "studio_slate",
            "name": "Gece Mavisi & Açık Gri",
            "left_bgr": (178, 182, 188),
            "right_bgr": (104, 86, 72),
            "top_bgr": (140, 134, 130),
        },
        "baseboard": {
            "height": 0.09,
            "z_bgr": (42, 46, 54),
            "x_bgr": (34, 38, 46),
            "border_bgr": (64, 70, 82),
        },
        "window": {
            "x1_ratio": 0.30,
            "x2_ratio": -0.22,
            "y1": 0.74,
            "y2_margin": 0.26,
            "mullions": 2,
            "style": "panoramic",
            "daylight": True,
        },
        "door": {
            "z_near": 0.26,
            "z_far": 1.04,
            "h_max": 1.68,
            "frame_bgr": (38, 42, 50),
            "leaf_bgr": (66, 72, 82),
        },
        "wall_style": "slat_accent",
        "starter_item": ("Çalışma Masası", "desk.obj", 138.0),
    },
    {
        "id": "mutfak",
        "title": "Mutfak",
        "subtitle": "Seramik karo • Tezgah üstü fayans & pencere",
        "badge": None,
        "size": {
            "id": "mutfak",
            "name": "Mutfak (4.2m x 3.4m)",
            "w": 4.35,
            "d": 3.7,
            "h": 2.05,
            "scale": 150.0,
            "cx": 640,
            "cy": 504,
            "w_m": 4.2,
            "d_m": 3.4,
        },
        "floor": {
            "id": "kitchen_tile",
            "name": "Taş Seramik Karo",
            "base_bgr": (184, 194, 202),
            "joint_bgr": (148, 158, 168),
            "type": "tiles",
        },
        "wall": {
            "id": "kitchen_cream",
            "name": "Ferah Mutfak Kremi",
            "left_bgr": (200, 212, 220),
            "right_bgr": (178, 190, 198),
            "top_bgr": (214, 224, 232),
        },
        "baseboard": {
            "height": 0.08,
            "z_bgr": (88, 94, 102),
            "x_bgr": (74, 80, 88),
            "border_bgr": (118, 124, 134),
        },
        "window": {
            "x1_ratio": 0.28,
            "x2_ratio": -0.20,
            "y1": 1.06,
            "y2_margin": 0.28,
            "mullions": 2,
            "style": "kitchen",
            "daylight": True,
        },
        "door": {
            "z_near": 0.28,
            "z_far": 1.10,
            "h_max": 1.72,
            "frame_bgr": (72, 78, 86),
            "leaf_bgr": (176, 186, 196),
        },
        "wall_style": "backsplash",
        "starter_item": ("Evyeli Mutfak Tezgahı", "kitchenSink.obj", 145.0),
    },
    {
        "id": "banyo",
        "title": "Banyo",
        "subtitle": "İtalyan mermeri • Duvar fayansı & buzlu cam",
        "badge": None,
        "size": {
            "id": "banyo",
            "name": "Banyo (2.8m x 2.5m)",
            "w": 3.25,
            "d": 3.05,
            "h": 1.95,
            "scale": 164.0,
            "cx": 640,
            "cy": 498,
            "w_m": 2.8,
            "d_m": 2.5,
        },
        "floor": {
            "id": "marble",
            "name": "İtalyan Mermeri",
            "base_bgr": (216, 222, 228),
            "joint_bgr": (176, 184, 194),
            "type": "tiles",
        },
        "wall": {
            "id": "spa_aqua",
            "name": "Spa Buz Mavisi Fayans",
            "left_bgr": (214, 212, 194),
            "right_bgr": (192, 192, 174),
            "top_bgr": (226, 224, 210),
        },
        "baseboard": {
            "height": 0.07,
            "z_bgr": (136, 144, 152),
            "x_bgr": (120, 128, 136),
            "border_bgr": (166, 174, 182),
        },
        "window": {
            "x1_ratio": 0.18,
            "x2_ratio": -0.16,
            "y1": 1.22,
            "y2_margin": 0.24,
            "mullions": 0,
            "style": "frosted",
            "daylight": False,
        },
        "door": {
            "z_near": 0.24,
            "z_far": 0.96,
            "h_max": 1.66,
            "frame_bgr": (92, 100, 110),
            "leaf_bgr": (204, 212, 218),
        },
        "wall_style": "full_tile",
        "starter_item": ("Banyo Lavabosu", "bathroomSink.obj", 98.0),
    },
]

# Oda kimliğiyle (room_id) O(1) profil erişimi sağlayan sözlük indeksi
ROOM_PRESET_MAP = {preset["id"]: preset for preset in ROOM_PRESETS}


class VirtualRoom(RoomProjection, RoomArchitecture):
    """Seçilen oda profiline göre 3B izometrik sanal stüdyo odasını ve mimari sınırlarını yönetir."""

    ROOM_PRESETS = ROOM_PRESETS
    DEFAULT_ROOM_ID = "standart"
    DEFAULT_FLOOR = ROOM_PRESETS[0]["floor"]
    DEFAULT_WALL = ROOM_PRESETS[0]["wall"]
    DEFAULT_SIZE = ROOM_PRESETS[0]["size"]

    # Tüm 3B oda çizimi, koordinat projeksiyonu ve mobilya yönleri bu sabit izometrik kamera açısına bağlıdır
    CAMERA_YAW = 215.0
    CAMERA_PITCH = 16.0

    def __init__(self, room_id=None):
        """Verilen oda kimliğine ait profili yükler; geçersiz kimlikte varsayılan geniş salona düşer."""
        preset_id = room_id if room_id in ROOM_PRESET_MAP else self.DEFAULT_ROOM_ID
        self.room_id = preset_id
        self.preset = ROOM_PRESET_MAP[preset_id]
        self._cached_studio = None

    @classmethod
    def get_presets(cls):
        """Tanımlı tüm oda profillerini sıralı liste olarak döner."""
        return cls.ROOM_PRESETS

    @classmethod
    def get_preset(cls, room_id):
        """Verilen oda kimliği için profil sözlüğünü (yoksa varsayılanı) döner."""
        return ROOM_PRESET_MAP.get(room_id, ROOM_PRESETS[0])

    # Aktif oda profilinin kamera ve mimari alt sözlüklerine salt-okunur erişim özellikleri
    @property
    def camera_yaw(self):
        return self.CAMERA_YAW

    @property
    def current_floor(self):
        return self.preset["floor"]

    @property
    def current_wall(self):
        return self.preset["wall"]

    @property
    def current_size(self):
        return self.preset["size"]

    @property
    def current_baseboard(self):
        return self.preset["baseboard"]

    @property
    def current_window(self):
        return self.preset["window"]

    @property
    def current_door(self):
        return self.preset["door"]

    @property
    def wall_style(self):
        return self.preset.get("wall_style")

    @property
    def starter_item(self):
        return self.preset.get("starter_item")

    def invalidate_cache(self):
        """Önbelleğe alınmış izometrik stüdyo tuvalini temizleyerek sonraki karede yeniden çizilmesini sağlar."""
        self._cached_studio = None

    def get_studio_canvas(self, w=1280, h=720):
        """İzometrik oda arka plan tuvalini önbellekten döner; henüz üretilmediyse bir kez çizer."""
        if self._cached_studio is None:
            self._cached_studio = self.create_isometric_studio(w, h)
        return self._cached_studio

    def get_px_per_meter(self):
        """Oda için fiziksel metre başına kalibre edilmiş 3B piksel sayısını döner."""
        sz = self.current_size
        px_per_m_u = (float(sz["w"]) * float(sz["scale"])) / max(0.5, float(sz["w_m"]))
        px_per_m_v = (float(sz["d"]) * float(sz["scale"])) / max(0.5, float(sz["d_m"]))
        return 0.5 * (px_per_m_u + px_per_m_v)

    def get_furniture_scale_factor(self):
        """
        Varsayılan geniş salona göre mobilya başlangıç ölçeği çarpanını döner.
        Böylece küçük odalarda (banyo, çalışma odası vb.) mobilyalar fiziksel metreyle uyumlu gelir.
        """
        base_sz = self.DEFAULT_SIZE
        base_ppm = 0.5 * (
            (float(base_sz["w"]) * float(base_sz["scale"])) / float(base_sz["w_m"])
            + (float(base_sz["d"]) * float(base_sz["scale"])) / float(base_sz["d_m"])
        )
        ratio = self.get_px_per_meter() / max(1.0, base_ppm)
        # Aşırı küçük veya aşırı büyük mobilya başlangıç ölçeğini önlemek için çarpanı sınırla
        return max(0.85, min(1.38, ratio))

    def get_cm_per_3d_px(self):
        """3B stüdyo pikseli başına fiziksel santimetre değerini döner."""
        return 100.0 / max(1.0, self.get_px_per_meter())

    def create_isometric_studio(self, w=1280, h=720):
        """Odanın tüm mimari katmanlarını sıfırdan çizip BGR tuval görüntüsü olarak döner."""
        return draw_isometric_studio(self, w, h)
