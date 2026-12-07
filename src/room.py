"""Sanal 3B stüdyo odasının sabit mimari ayarları ve tuval önbelleği."""

from src.room_architecture import RoomArchitecture
from src.room_isometric import draw_isometric_studio
from src.room_projection import RoomProjection


class VirtualRoom(RoomProjection, RoomArchitecture):
    """Sabit 3B izometrik sanal stüdyo odasını ve mimari sınırlarını yönetir."""

    DEFAULT_FLOOR = {
        "id": "oak",
        "name": "Açık Meşe Parke",
        "base_bgr": (155, 190, 215),
        "joint_bgr": (125, 160, 185),
        "type": "parquet",
    }

    DEFAULT_WALL = {
        "id": "ivory",
        "name": "Sıcak Fildişi",
        "left_bgr": (195, 205, 215),
        "right_bgr": (170, 180, 190),
        "top_bgr": (210, 220, 230),
    }

    DEFAULT_SIZE = {
        "id": "standart",
        "name": "Standart Salon (6.5m x 5.5m)",
        "w": 5.6,
        "d": 5.4,
        "h": 2.15,
        "scale": 140.0,
        "cx": 640,
        "cy": 510,
        "w_m": 6.5,
        "d_m": 5.5,
    }

    CAMERA_YAW = 215.0
    CAMERA_PITCH = 16.0

    def __init__(self):
        self._cached_studio = None

    @property
    def camera_yaw(self):
        return self.CAMERA_YAW

    @property
    def current_floor(self):
        return self.DEFAULT_FLOOR

    @property
    def current_wall(self):
        return self.DEFAULT_WALL

    @property
    def current_size(self):
        return self.DEFAULT_SIZE

    def invalidate_cache(self):
        self._cached_studio = None

    def get_studio_canvas(self, w=1280, h=720):
        if self._cached_studio is None:
            self._cached_studio = self.create_isometric_studio(w, h)
        return self._cached_studio

    def get_px_per_meter(self):
        """Oda için fiziksel metre başına kalibre edilmiş 3B piksel sayısını döner."""
        sz = self.current_size
        px_per_m_u = (float(sz["w"]) * float(sz["scale"])) / max(0.5, float(sz["w_m"]))
        px_per_m_v = (float(sz["d"]) * float(sz["scale"])) / max(0.5, float(sz["d_m"]))
        return 0.5 * (px_per_m_u + px_per_m_v)

    def get_cm_per_3d_px(self):
        """3B stüdyo pikseli başına fiziksel santimetre değerini döner."""
        return 100.0 / max(1.0, self.get_px_per_meter())

    def create_isometric_studio(self, w=1280, h=720):
        return draw_isometric_studio(self, w, h)
