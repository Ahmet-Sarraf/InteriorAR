"""Sanal odanın ayarları, kayıt biçimi ve tuval önbelleği."""

from src.room_architecture import RoomArchitecture
from src.room_blueprint import draw_cad_blueprint
from src.room_camera import RoomCamera
from src.room_isometric import draw_isometric_studio
from src.room_projection import RoomProjection

class VirtualRoom(RoomProjection, RoomArchitecture, RoomCamera):
    """Sanal mimari oda boyutlarını, 3B izometrik stüdyoyu, 2B CAD kat planını ve AR zeminini yönetir."""

    FLOOR_MATERIALS = [
        {
            "id": "oak",
            "name": "Açık Meşe Parke",
            "base_bgr": (155, 190, 215),
            "joint_bgr": (125, 160, 185),
            "type": "parquet"
        },
        {
            "id": "walnut",
            "name": "Koyu Ceviz Parke",
            "base_bgr": (42, 56, 80),
            "joint_bgr": (28, 40, 60),
            "type": "parquet"
        },
        {
            "id": "marble",
            "name": "İtalyan Mermeri",
            "base_bgr": (225, 230, 235),
            "joint_bgr": (185, 195, 205),
            "type": "tiles"
        },
        {
            "id": "concrete",
            "name": "Modern Mimari Beton",
            "base_bgr": (58, 62, 70),
            "joint_bgr": (42, 46, 52),
            "type": "slabs"
        },
        {
            "id": "cad_grid",
            "name": "Minimal CAD Izgara",
            "base_bgr": (25, 28, 35),
            "joint_bgr": (50, 56, 68),
            "type": "grid"
        },
    ]

    WALL_COLORS = [
        {
            "id": "ivory",
            "name": "Sıcak Fildişi",
            "left_bgr": (195, 205, 215),
            "right_bgr": (170, 180, 190),
            "top_bgr": (210, 220, 230)
        },
        {
            "id": "sage",
            "name": "Adaçayı Yeşili",
            "left_bgr": (145, 168, 148),
            "right_bgr": (122, 142, 125),
            "top_bgr": (160, 182, 162)
        },
        {
            "id": "warm_grey",
            "name": "İskandinav Gri",
            "left_bgr": (160, 165, 175),
            "right_bgr": (138, 142, 150),
            "top_bgr": (175, 180, 190)
        },
        {
            "id": "navy",
            "name": "Derin Gece Mavisi",
            "left_bgr": (72, 52, 42),
            "right_bgr": (54, 38, 30),
            "top_bgr": (85, 62, 52)
        },
    ]

    ROOM_SIZES = [
        {
            "id": "standart",
            "name": "Standart Salon (6.5m x 5.5m)",
            "w": 5.6, "d": 5.4, "h": 2.15,
            "scale": 140.0, "cx": 640, "cy": 510,
            "w_m": 6.5, "d_m": 5.5
        },
        {
            "id": "genis",
            "name": "Geniş Açık Plan (8.0m x 6.5m)",
            "w": 6.3, "d": 6.0, "h": 2.25,
            "scale": 130.0, "cx": 640, "cy": 515,
            "w_m": 8.0, "d_m": 6.5
        },
        {
            "id": "kompakt",
            "name": "Kompakt Oda (5.0m x 4.2m)",
            "w": 4.8, "d": 4.6, "h": 2.05,
            "scale": 150.0, "cx": 640, "cy": 505,
            "w_m": 5.0, "d_m": 4.2
        },
    ]

    CAMERA_ANGLES = (215.0, 305.0, 35.0, 125.0)

    def __init__(self, floor_idx=0, wall_idx=0, size_idx=0, view_angle_idx=0):
        self.floor_idx = floor_idx % len(self.FLOOR_MATERIALS)
        self.wall_idx = wall_idx % len(self.WALL_COLORS)
        self.size_idx = size_idx % len(self.ROOM_SIZES)
        self.view_angle_idx = view_angle_idx % len(self.CAMERA_ANGLES)
        self._cached_studio = None
        self._cached_blueprint = None

        # Canlı AR kamera zemin kalibrasyonu ve isteğe bağlı 4-noktalı homografi parametreleri
        self.ar_pitch = 16.0
        self.ar_cy_offset = 0.0
        self.ar_homography_pts = None
        self._ar_H = None
        self._ar_H_inv = None

    @property
    def camera_yaw(self):
        return self.CAMERA_ANGLES[self.view_angle_idx]

    def cycle_view_angle(self, step=1):
        self.view_angle_idx = (self.view_angle_idx + step) % len(self.CAMERA_ANGLES)
        self.invalidate_cache()
        return self.camera_yaw

    @property
    def current_floor(self):
        return self.FLOOR_MATERIALS[self.floor_idx]

    @property
    def current_wall(self):
        return self.WALL_COLORS[self.wall_idx]

    @property
    def current_size(self):
        return self.ROOM_SIZES[self.size_idx]

    def cycle_floor(self):
        self.floor_idx = (self.floor_idx + 1) % len(self.FLOOR_MATERIALS)
        self.invalidate_cache()
        return self.current_floor

    def cycle_wall(self):
        self.wall_idx = (self.wall_idx + 1) % len(self.WALL_COLORS)
        self.invalidate_cache()
        return self.current_wall

    def cycle_size(self):
        self.size_idx = (self.size_idx + 1) % len(self.ROOM_SIZES)
        self.invalidate_cache()
        return self.current_size

    def invalidate_cache(self):
        self._cached_studio = None
        self._cached_blueprint = None

    def to_dict(self):
        return {
            "floor_id": self.current_floor["id"],
            "wall_id": self.current_wall["id"],
            "size_id": self.current_size["id"],
            "view_angle_idx": int(self.view_angle_idx),
            "ar_pitch": float(self.ar_pitch),
            "ar_cy_offset": float(self.ar_cy_offset),
            "ar_homography_pts": self.ar_homography_pts.tolist() if self.ar_homography_pts is not None else None,
        }

    def from_dict(self, data):
        if not data:
            return
        floor_id = data.get("floor_id")
        wall_id = data.get("wall_id")
        size_id = data.get("size_id")

        for i, f in enumerate(self.FLOOR_MATERIALS):
            if f["id"] == floor_id:
                self.floor_idx = i
                break
        for i, w in enumerate(self.WALL_COLORS):
            if w["id"] == wall_id:
                self.wall_idx = i
                break
        for i, s in enumerate(self.ROOM_SIZES):
            if s["id"] == size_id:
                self.size_idx = i
                break
        self.view_angle_idx = int(data.get("view_angle_idx", 0)) % len(self.CAMERA_ANGLES)
        if "ar_pitch" in data:
            self.ar_pitch = float(data["ar_pitch"])
        if "ar_cy_offset" in data:
            self.ar_cy_offset = float(data["ar_cy_offset"])
        if "ar_homography_pts" in data:
            pts = data["ar_homography_pts"]
            if pts is not None:
                self.set_ar_homography_quad(pts)
            else:
                self.clear_ar_homography()
        self.invalidate_cache()

    def get_studio_canvas(self, w=1280, h=720):
        if self._cached_studio is None:
            self._cached_studio = self.create_isometric_studio(w, h)
        return self._cached_studio

    def get_blueprint_canvas(self, w=1280, h=720):
        if self._cached_blueprint is None:
            self._cached_blueprint = self.create_cad_blueprint(w, h)
        return self._cached_blueprint

    def get_px_per_meter(self):
        """Aktif oda boyutu için fiziksel metre başına kalibre edilmiş 3B piksel sayısını döner."""
        sz = self.current_size
        px_per_m_u = (float(sz["w"]) * float(sz["scale"])) / max(0.5, float(sz["w_m"]))
        px_per_m_v = (float(sz["d"]) * float(sz["scale"])) / max(0.5, float(sz["d_m"]))
        return 0.5 * (px_per_m_u + px_per_m_v)

    def get_cm_per_3d_px(self):
        """Aktif oda boyutu için 3B stüdyo pikseli başına fiziksel santimetre değerini döner."""
        return 100.0 / max(1.0, self.get_px_per_meter())

    def create_isometric_studio(self, w=1280, h=720):
        return draw_isometric_studio(self, w, h)

    def create_cad_blueprint(self, w=1280, h=720):
        return draw_cad_blueprint(self, w, h)
