"""
3B Mobilya ve Render Modülü
Wavefront OBJ/MTL yüklemeyi, vektörize 3B projeksiyon ve dönüşümleri, renk boyamayı,
dışbükey zarf (convex-hull) zemin gölgesini, masaüstü/duvar yükseltmeyi ve çarpışmayı yönetir.
"""

import os
import math
import cv2
import numpy as np
from src.text_renderer import put_text, get_text_size


# Kopyalama veya yeniden oluşturma sırasında OBJ dosyalarını tekrar ayrıştırmamak için bellek önbelleği
_MODEL_CACHE = {}

TABLETOP_KEYWORDS = (
    "laptop", "computerscreen", "computerkeyboard", "computermouse",
    "books", "lamproundtable", "lampsquaretable", "toaster",
    "kitchencoffeemachine", "kitchenblender", "kitchenmicrowave",
    "radio", "speakersmall", "plantsmall", "pillow", "bear",
    "televisionantenna", "televisionmodern", "televisionvintage",
)

SURFACE_PROVIDER_KEYWORDS = (
    "table", "desk", "sidetable", "cabinettelevision", "cabinetbed",
    "kitchenbar", "kitchensink", "kitchenstove", "bed", "loungesofa",
    "loungedesignsofa", "bookcaseopenlow", "bench", "bathroomcabinet",
)

WALL_MOUNT_KEYWORDS = (
    "lampwall", "bathroommirror", "hoodlarge", "hoodmodern",
    "kitchencabinetupper", "wallclock", "wallpainting", "clock",
    "painting", "walldecor",
)

CEILING_MOUNT_KEYWORDS = (
    "ceilingfan", "lampsquareceiling",
)


class OBJModel:
    """Saf Python/NumPy tabanlı hafif Wavefront OBJ ayrıştırıcı ve vektörize 3B ağ (mesh) sınıfı."""
    def __init__(self, obj_path):
        self.vertices = []
        self.faces = []      # 0-tabanlı köşe indis dizileri listesi
        self.face_materials = []
        self.materials = {}  # materyal_adı: 0..255 aralığında (B, G, R)
        self.current_mat = None
        self.base_hull_3d = None

        self._load_obj(obj_path)
        self._center_and_normalize()
        self._precompute_face_attributes()

    def _load_obj(self, obj_path):
        if not os.path.exists(obj_path):
            raise FileNotFoundError(f"Model file not found: {obj_path}")

        base_dir = os.path.dirname(obj_path)

        with open(obj_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if parts[0] == 'mtllib' and len(parts) > 1:
                    mtl_file = os.path.join(base_dir, parts[1])
                    self._load_mtl(mtl_file)
                elif parts[0] == 'usemtl' and len(parts) > 1:
                    self.current_mat = parts[1]
                elif parts[0] == 'v' and len(parts) >= 4:
                    vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                    self.vertices.append([vx, vy, vz])
                elif parts[0] == 'f' and len(parts) >= 4:
                    face_v = []
                    for p in parts[1:]:
                        idx = int(p.split('/')[0])
                        face_v.append(idx - 1 if idx > 0 else len(self.vertices) + idx)
                    if len(face_v) >= 3:
                        self.faces.append(np.array(face_v, dtype=np.int32))
                        self.face_materials.append(self.current_mat)

        self.vertices = np.array(self.vertices, dtype=np.float32)

    def _load_mtl(self, mtl_path):
        if not os.path.exists(mtl_path):
            return
        curr_mat = None
        with open(mtl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts or line.startswith('#'):
                    continue
                if parts[0] == 'newmtl' and len(parts) > 1:
                    curr_mat = parts[1]
                elif parts[0] == 'Kd' and len(parts) >= 4 and curr_mat:
                    r, g, b = float(parts[1]), float(parts[2]), float(parts[3])
                    self.materials[curr_mat] = (int(b * 255), int(g * 255), int(r * 255))

    def _center_and_normalize(self):
        """Köşeleri orijin etrafında ortalar, en büyük boyutu 1.0'a ölçekler ve taban dışbükey zarfını çıkarır."""
        if len(self.vertices) == 0:
            self.dimensions = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            return
        min_vals = np.min(self.vertices, axis=0)
        max_vals = np.max(self.vertices, axis=0)
        center = (min_vals + max_vals) / 2.0
        self.vertices -= center

        scale = np.max(max_vals - min_vals)
        if scale > 0:
            self.vertices /= scale

        # Normalize edilmiş 3B sınır boyutları (genişlik X, yükseklik Y, derinlik Z)
        self.dimensions = (max_vals - min_vals) / (scale if scale > 0 else 1.0)

        # Zemin düzleminde (y = -dy/2) gerçek 2B XZ dışbükey zarf (convex hull) taban izini hesapla
        dx, dy, dz = self.dimensions
        y_floor = -float(dy) * 0.5
        xz_pts = (self.vertices[:, [0, 2]] * 1000.0).astype(np.float32)
        if len(xz_pts) >= 3:
            hull = cv2.convexHull(xz_pts)
            if hull is not None and len(hull) >= 3:
                hull_xz = (hull.reshape(-1, 2) / 1000.0) * 0.96
                ox, oz = -0.025 * float(dx), -0.025 * float(dz)
                y_col = np.full((len(hull_xz), 1), y_floor, dtype=np.float32)
                self.base_hull_3d = np.column_stack([
                    hull_xz[:, 0] + ox,
                    y_col,
                    hull_xz[:, 1] + oz
                ]).astype(np.float32)

    def _precompute_face_attributes(self):
        """Vektörize çizim için yüzey merkezlerini, birim normalleri ve temel renkleri önceden hesaplar."""
        num_faces = len(self.faces)
        if num_faces == 0 or len(self.vertices) == 0:
            self.face_centroids = np.zeros((0, 3), dtype=np.float32)
            self.face_normals = np.zeros((0, 3), dtype=np.float32)
            self.face_base_colors = np.zeros((0, 3), dtype=np.float32)
            self.face_paintable = np.zeros((0,), dtype=bool)
            self.face_specular = np.zeros((0,), dtype=bool)
            return

        centroids = np.empty((num_faces, 3), dtype=np.float32)
        normals = np.empty((num_faces, 3), dtype=np.float32)
        base_colors = np.empty((num_faces, 3), dtype=np.float32)
        paintable = np.empty((num_faces,), dtype=bool)

        for i, face in enumerate(self.faces):
            pts = self.vertices[face]
            centroids[i] = np.mean(pts, axis=0)

            v0, v1, v2 = pts[0], pts[1], pts[2]
            n = np.cross(v1 - v0, v2 - v0)
            norm_len = float(np.linalg.norm(n))
            if norm_len > 1e-6:
                normals[i] = n / norm_len
            else:
                normals[i] = (0.0, 1.0, 0.0)

            mat_name = self.face_materials[i]
            base_colors[i] = self.materials.get(mat_name, (180, 180, 180))
            paintable[i] = (not mat_name) or ('metal' not in mat_name.lower() and 'glass' not in mat_name.lower())

        self.face_centroids = centroids
        self.face_normals = normals
        self.face_base_colors = base_colors
        self.face_paintable = paintable
        self.face_specular = ~paintable


def get_cached_model(obj_path):
    """Hızlı kopyalama ve sahneye ekleme için önbellekli OBJModel nesnesini döner."""
    abs_path = os.path.abspath(obj_path)
    if abs_path not in _MODEL_CACHE:
        _MODEL_CACHE[abs_path] = OBJModel(abs_path)
    return _MODEL_CACHE[abs_path]


class FurnitureItem:
    """
    Odaya yerleştirilen etkileşimli 3B/2B mobilya nesnesi.
    3B izometrik stüdyo, Canlı AR ve 2B kat planı projeksiyonunu, masaüstü istiflemeyi ve çarpışmayı destekler.
    """
    def __init__(self, name, obj_path, initial_pos=(320, 320), initial_scale=250.0):
        self.name = name
        self.obj_path = obj_path
        self.model = get_cached_model(obj_path)
        self.pos = np.array(initial_pos, dtype=np.float32)  # (x, y) ekran pikseli
        self.scale = float(initial_scale)                   # piksel ölçeği
        # 215° yatay açı (yaw) ve 16° eğim (pitch) modeli doğal izometrik cephede konumlandırır
        self.rotation_y = 215.0
        self.rotation_x = 16.0
        self.custom_color = None                           # ana materyal için (B, G, R) renk geçersiz kılması
        self.is_grabbed = False
        self.is_colliding = False
        self.obstruction_warning = None
        self.is_locked = False
        self.bounding_box = (0, 0, 0, 0)                   # (x1, y1, x2, y2) görsel ekran sınırları
        self.footprint_box = (0, 0, 0, 0)                  # (fx1, fy1, fx2, fy2) zemin taban izi sınırları

        base_fname = os.path.splitext(os.path.basename(obj_path))[0].lower()
        self.asset_id = base_fname
        self.is_floor_item = ('rug' in base_fname or (base_fname.startswith('floor') and 'lamp' not in base_fname))
        self.is_tabletop_item = any(k in base_fname for k in TABLETOP_KEYWORDS)
        self._default_wall_item = any(k in base_fname for k in WALL_MOUNT_KEYWORDS) or (base_fname == "coatrack")
        self.is_wall_item = self._default_wall_item
        self.is_ceiling_item = any(k in base_fname for k in CEILING_MOUNT_KEYWORDS)
        self.is_surface_provider = (
            not self.is_tabletop_item
            and not self.is_floor_item
            and any(k in base_fname for k in SURFACE_PROVIDER_KEYWORDS)
            and 'upper' not in base_fname
        )

        # Duvar/tavan eşyaları için varsayılan piksel yüksekliği; masaüstü eşyalarda dinamik hesaplanır
        if self.is_ceiling_item:
            self.elevation_px = 140.0
        elif self.is_wall_item:
            self.elevation_px = 58.0
        else:
            self.elevation_px = 0.0

    @property
    def render_layer(self):
        """Dikey çizim katmanı indisini döner: 0=Halı, 1=Mobilya, 2=Masaüstü/Duvar, 3=Tavan."""
        if self.is_floor_item:
            return 0
        if self.is_ceiling_item:
            return 3
        if self.is_tabletop_item or self.is_wall_item or self.elevation_px > 5.0:
            return 2
        return 1

    def get_ground_offset_y(self, top_down_mode=False, pitch_deg=16.0):
        """3B merkezden zemin temas noktasına (y = -dy/2) düşey ekran piksel farkını döner."""
        if top_down_mode or self.is_floor_item or not hasattr(self.model, "dimensions"):
            return 0.0
        dy = float(self.model.dimensions[1])
        return 0.5 * dy * self.scale * math.cos(math.radians(float(pitch_deg)))

    def get_metric_dimensions_cm(self, room=None):
        """Aktif oda boyutuna göre kalibre edilmiş fiziksel (genişlik, derinlik, yükseklik) cm ölçüsünü döner."""
        dx, dy, dz = getattr(self.model, "dimensions", (0.7, 0.7, 0.7))
        cm_per_px = room.get_cm_per_3d_px() if room is not None else 0.80
        w_cm = max(10, int(round(float(dx) * float(self.scale) * cm_per_px)))
        d_cm = max(10, int(round(float(dz) * float(self.scale) * cm_per_px)))
        h_cm = max(10, int(round(float(dy) * float(self.scale) * cm_per_px)))
        return w_cm, d_cm, h_cm

    def get_surface_height_px(self):
        """Masaüstü eşyaların yerleştirileceği üst yüzey piksel yüksekliğini döner."""
        if not hasattr(self.model, "dimensions"):
            return 36.0
        dy = float(self.model.dimensions[1])
        # Alçak yüzeyler (yatak, sehpa, kanepe) ile yüksek yüzeyler (masa, tezgah) için çarpan ayrımı
        factor = 0.42 if any(k in self.asset_id for k in ("bed", "coffee", "sofa", "lounge", "bench")) else 0.58
        return max(18.0, min(72.0, dy * self.scale * factor))

    def to_dict(self):
        """Mobilya durumunu JSON uyumlu sözlüğe dönüştürür."""
        return {
            "name": self.name,
            "obj_file": os.path.basename(self.obj_path),
            "pos": [float(self.pos[0]), float(self.pos[1])],
            "scale": float(self.scale),
            "rotation_y": float(self.rotation_y),
            "elevation_px": float(self.elevation_px),
            "is_wall_item": bool(self.is_wall_item),
            "is_locked": bool(self.is_locked),
            "auto_wall_mounted": bool(getattr(self, "_auto_wall_mounted", False)),
            "custom_color": list(self.custom_color) if self.custom_color is not None else None
        }

    @classmethod
    def from_dict(cls, data, models_dir, top_down_mode=False):
        """Sözlük verisinden FurnitureItem nesnesini geri yükler."""
        obj_path = os.path.join(models_dir, data["obj_file"])
        item = cls(
            data["name"],
            obj_path,
            initial_pos=tuple(data["pos"]),
            initial_scale=float(data["scale"])
        )
        item.rotation_y = float(data.get("rotation_y", 215.0))
        item.rotation_x = 89.0 if top_down_mode else 16.0
        item.is_locked = bool(data.get("is_locked", False))
        item._auto_wall_mounted = bool(data.get("auto_wall_mounted", False))
        if "is_wall_item" in data:
            item.is_wall_item = bool(data["is_wall_item"])
        if "elevation_px" in data:
            item.elevation_px = float(data["elevation_px"])
        if data.get("custom_color") is not None:
            item.custom_color = tuple(int(c) for c in data["custom_color"])
        return item

    def clone(self, offset=(45, 25)):
        """Ölçek, açı, yükseklik ve rengi koruyarak mobilyanın bağımsız kopyasını oluşturur."""
        new_pos = (float(self.pos[0] + offset[0]), float(self.pos[1] + offset[1]))
        copied = FurnitureItem(self.name, self.obj_path, initial_pos=new_pos, initial_scale=self.scale)
        copied.rotation_y = self.rotation_y
        copied.rotation_x = self.rotation_x
        copied.is_wall_item = self.is_wall_item
        copied._auto_wall_mounted = getattr(self, "_auto_wall_mounted", False)
        copied.elevation_px = self.elevation_px
        copied.custom_color = self.custom_color
        return copied

    def contains_point(self, pt):
        """Verilen 2B ekran noktasının (x, y) eşyanın etkileşim sınırları içinde olup olmadığını döner."""
        if pt is None:
            return False
        x, y = pt
        x1, y1, x2, y2 = self.bounding_box
        pad = 20
        return (x1 - pad <= x <= x2 + pad) and (y1 - pad <= y <= y2 + pad)

    def get_footprint_rect(self):
        """Eşyanın konumu etrafındaki yaklaşık zemin taban izi dikdörtgenini (x1, y1, x2, y2) döner."""
        if self.footprint_box != (0, 0, 0, 0):
            return self.footprint_box
        dx, _, dz = getattr(self.model, "dimensions", (0.7, 0.7, 0.7))
        rad_y = math.radians(self.rotation_y)
        eff_w = (abs(dx * math.cos(rad_y)) + abs(dz * math.sin(rad_y))) * self.scale * 0.42
        eff_d = (abs(dx * math.sin(rad_y)) + abs(dz * math.cos(rad_y))) * self.scale * 0.28
        cx, cy = float(self.pos[0]), float(self.pos[1])
        return (cx - eff_w, cy - eff_d, cx + eff_w, cy + eff_d)

    def overlaps_with(self, other, shrink=0.56):
        """
        Bu eşyanın taban izinin `other` ile fiziksel olarak çakışıp çakışmadığını denetler.
        Halılar, farklı katmanlar ve doğal eşleşmeler (masa-sandalye, yatak-komodin, kanepe-puf) hariç tutulur.
        """
        if other is self:
            return False
        if self.is_floor_item or other.is_floor_item:
            return False
        if self.render_layer != other.render_layer:
            return False

        pair_ids = (self.asset_id, other.asset_id)
        # Sandalye ve taburelerin masa/tezgah altına girmesine izin ver
        if any("chair" in x or "stool" in x for x in pair_ids) and any("desk" in x or "table" in x or "bar" in x for x in pair_ids):
            return False
        # Komodinlerin yatağın hemen yanında durmasına izin ver
        if any("cabinetbed" in x or "sidetable" in x for x in pair_ids) and any("bed" in x for x in pair_ids):
            return False
        # Pufların kanepe/koltuk yanında durmasına izin ver
        if any("ottoman" in x for x in pair_ids) and any("sofa" in x or "lounge" in x for x in pair_ids):
            return False

        ax1, ay1, ax2, ay2 = self.get_footprint_rect()
        bx1, by1, bx2, by2 = other.get_footprint_rect()

        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        aw, ah = (ax2 - ax1) * 0.5 * shrink, (ay2 - ay1) * 0.5 * shrink
        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        bw, bh = (bx2 - bx1) * 0.5 * shrink, (by2 - by1) * 0.5 * shrink

        return (abs(acx - bcx) < (aw + bw)) and (abs(acy - bcy) < (ah + bh))

    def update_transform(self, delta_x=0, delta_y=0, delta_scale=0, delta_rot=0):
        self.pos[0] += delta_x
        self.pos[1] += delta_y
        self.scale = max(45.0, min(350.0, self.scale + delta_scale))
        self.rotation_y = (self.rotation_y + delta_rot) % 360.0

    def _compute_frame_transform(self, frame_shape, top_down_mode=False, target_pitch=16.0, room_yaw=215.0):
        """Eğim geçişini yumuşatır ve 3B model köşelerini 2B ekran uzayına izdüşürür."""
        h, w = frame_shape[:2]
        base_pitch = float(target_pitch)
        target_rx = 89.0 if top_down_mode else base_pitch
        self.rotation_x = 0.78 * self.rotation_x + 0.22 * target_rx

        pitch_span = max(1.0, 89.0 - base_pitch)
        plan_blend = max(0.0, min(1.0, (89.0 - self.rotation_x) / pitch_span))
        eff_elev_y = float(self.elevation_px) * plan_blend
        eff_yaw_deg = (self.rotation_y + plan_blend * (float(room_yaw) - 215.0)) - (1.0 - plan_blend) * 35.0

        rad_y = np.radians(eff_yaw_deg)
        rad_x = np.radians(self.rotation_x)

        cos_y, sin_y = float(np.cos(rad_y)), float(np.sin(rad_y))
        Ry = np.array([
            [cos_y, 0.0, sin_y],
            [0.0, 1.0, 0.0],
            [-sin_y, 0.0, cos_y]
        ], dtype=np.float32)

        cos_x, sin_x = float(np.cos(rad_x)), float(np.sin(rad_x))
        Rx = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cos_x, -sin_x],
            [0.0, sin_x, cos_x]
        ], dtype=np.float32)

        R = Rx @ Ry
        rot_v = self.model.vertices @ R.T
        screen_x = rot_v[:, 0] * self.scale + self.pos[0]
        screen_y = -rot_v[:, 1] * self.scale + self.pos[1] - eff_elev_y
        screen_pts = np.column_stack((screen_x, screen_y)).astype(np.int32)

        x1 = max(0, int(np.min(screen_x)))
        y1 = max(0, int(np.min(screen_y)))
        x2 = min(w, int(np.max(screen_x)))
        y2 = min(h, int(np.max(screen_y)))
        self.bounding_box = (x1, y1, x2, y2)

        is_plan_view = (self.rotation_x > 55.0)
        return R, Ry, Rx, cos_x, sin_x, rad_y, eff_elev_y, is_plan_view, screen_pts

    def _compute_shadow_and_footprint(self, frame, R, cos_x, eff_elev_y, is_plan_view, draw_shadow=True):
        """Zemin taban izi kutusunu günceller ve 3B görünümde çift katmanlı yumuşak temas gölgesi çizer."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.bounding_box
        if self.is_floor_item or not hasattr(self.model, "dimensions"):
            self.footprint_box = (float(x1), float(y1), float(x2), float(y2))
            return

        if self.model.base_hull_3d is not None:
            base_ring = self.model.base_hull_3d
        else:
            dx, dy, dz = self.model.dimensions
            y_floor = -float(dy) * 0.5
            hx, hz = float(dx) * 0.48, float(dz) * 0.48
            base_ring = np.array([
                [-hx, y_floor, -hz], [hx, y_floor, -hz],
                [hx, y_floor, hz], [-hx, y_floor, hz]
            ], dtype=np.float32)

        rot_sh = base_ring @ R.T
        sh_x = rot_sh[:, 0] * self.scale + self.pos[0]
        sh_y = -rot_sh[:, 1] * self.scale + self.pos[1] - eff_elev_y + (5.0 if self.is_grabbed else 2.0)
        sh_pts = np.column_stack((sh_x, sh_y)).astype(np.int32)

        y_floor_val = -float(self.model.dimensions[1]) * 0.5
        center_y_shift = -cos_x * y_floor_val * self.scale
        fx1 = float(np.min(sh_x))
        fy1 = float(np.min(-rot_sh[:, 1] * self.scale + self.pos[1] - center_y_shift))
        fx2 = float(np.max(sh_x))
        fy2 = float(np.max(-rot_sh[:, 1] * self.scale + self.pos[1] - center_y_shift))
        self.footprint_box = (fx1, fy1, fx2, fy2)

        if not draw_shadow or is_plan_view:
            return

        # Çift katmanlı yumuşak temas gölgesi (yarı gölge + çekirdek gölge)
        sx1 = max(0, int(np.min(sh_x)) - 10)
        sy1 = max(0, int(np.min(sh_y)) - 8)
        sx2 = min(w, int(np.max(sh_x)) + 12)
        sy2 = min(h, int(np.max(sh_y)) + 10)
        if sx2 > sx1 and sy2 > sy1:
            roi = frame[sy1:sy2, sx1:sx2]
            local_pts = sh_pts - np.array([[sx1, sy1]], dtype=np.int32)
            # Sağ üst pencere/ana ışıktan uzağa hafif yarı gölge kaydırması
            penumbra_pts = local_pts + np.array([[3, 2]], dtype=np.int32)
            sh_overlay = roi.copy()
            sh_col = (15, 15, 95) if (self.is_grabbed and self.is_colliding) else (10, 12, 16)
            cv2.fillPoly(sh_overlay, [penumbra_pts], sh_col, lineType=cv2.LINE_AA)
            cv2.addWeighted(sh_overlay, 0.14 if self.is_grabbed else 0.18, roi, 0.86 if self.is_grabbed else 0.82, 0, roi)

            core_overlay = roi.copy()
            cv2.fillPoly(core_overlay, [local_pts], sh_col, lineType=cv2.LINE_AA)
            alpha_core = 0.20 if self.is_grabbed else 0.28
            cv2.addWeighted(core_overlay, alpha_core, roi, 1.0 - alpha_core, 0, roi)
            if self.is_grabbed:
                outline_col = (40, 60, 255) if self.is_colliding else (0, 220, 255)
                cv2.polylines(roi, [local_pts], True, outline_col, 1, lineType=cv2.LINE_AA)

    def _shade_visible_faces(self, rot_normals_room, rot_normals_cam, visible_indices, ambient_gain=1.0, ambient_tint=(1.0, 1.0, 1.0)):
        """Görünür yüzeylere 3 noktalı stüdyo aydınlatması ve AR ortam ışığı kazancı/tonu uygular."""
        n_room = rot_normals_room[visible_indices]
        n_cam = rot_normals_cam[visible_indices]

        key_dir = np.array([0.35, 0.82, 0.45], dtype=np.float32)
        key_dir /= float(np.linalg.norm(key_dir))
        fill_dir = np.array([-0.25, 0.30, 0.92], dtype=np.float32)
        fill_dir /= float(np.linalg.norm(fill_dir))
        half_vec = np.array([0.22, 0.55, 0.80], dtype=np.float32)
        half_vec /= float(np.linalg.norm(half_vec))

        key_diff = np.clip(n_room @ key_dir, 0.0, 1.0)
        fill_diff = np.clip(n_room @ fill_dir, 0.0, 1.0)
        hemi_ao = 0.38 + 0.14 * np.clip(n_room[:, 1], -0.5, 1.0)

        colors = self.model.face_base_colors[visible_indices].copy()
        if self.custom_color is not None:
            paint_mask = self.model.face_paintable[visible_indices]
            colors[paint_mask] = self.custom_color

        # Yönlü ana ışık, sıcak pencere yansıması ve yarıküre ortam ışığını AR ışık çarpanıyla birleştir
        tint_arr = np.array([[ambient_tint[0], ambient_tint[1], ambient_tint[2]]], dtype=np.float32)
        light_rgb = (
            hemi_ao[:, np.newaxis]
            + 0.54 * key_diff[:, np.newaxis]
            + 0.14 * fill_diff[:, np.newaxis] * np.array([[0.90, 0.96, 1.04]], dtype=np.float32)
        ) * float(ambient_gain) * tint_arr
        shaded = colors * np.clip(light_rgb, 0.28, 1.18)

        # Metal ve cam yüzeylerde hafif Blinn-Phong parlama (specular) vurgusu
        if hasattr(self.model, "face_specular"):
            spec_mask = self.model.face_specular[visible_indices]
            if np.any(spec_mask):
                spec_pow = (np.clip(n_cam[spec_mask] @ half_vec, 0.0, 1.0) ** 14) * 52.0 * float(ambient_gain)
                shaded[spec_mask] += spec_pow[:, np.newaxis]

        return np.clip(shaded, 0, 255).astype(np.uint8)

    def _draw_overlays_and_badges(self, frame, is_plan_view, rad_y, show_lock_badge=False, room=None):
        """3B görünümde kilit/çarpışma/ölçü rozetlerini, 2B görünümde CAD yön okunu ve ölçü etiketini çizer."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.bounding_box

        # 3B görünümde kilit, mimari engel, çarpışma veya ölçü rozeti
        if self.is_locked and (show_lock_badge or self.is_grabbed) and not is_plan_view:
            lock_tag = "KİLİTLİ"
            (tw, th), _ = get_text_size(lock_tag, 0.34, 1)
            tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
            ty = max(65, y1 - 8)
            cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (30, 52, 82), -1)
            cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (80, 185, 255), 1, cv2.LINE_AA)
            put_text(frame, lock_tag, (tx, ty), 0.34, (130, 220, 255), 1)
        elif self.obstruction_warning and not is_plan_view:
            warn_tag = self.obstruction_warning
            (tw, th), _ = get_text_size(warn_tag, 0.36, 2)
            tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
            ty = max(65, y1 - 8)
            cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (15, 65, 165), -1)
            cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (40, 160, 255), 1, cv2.LINE_AA)
            put_text(frame, warn_tag, (tx, ty), 0.36, (255, 255, 255), 2)
        elif self.is_grabbed and not is_plan_view:
            if self.is_colliding:
                warn_tag = "ÇARPIŞMA UYARISI!"
                (tw, th), _ = get_text_size(warn_tag, 0.38, 2)
                tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
                ty = max(65, y1 - 8)
                cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (20, 25, 160), -1)
                cv2.rectangle(frame, (tx - 6, ty - th - 4), (tx + tw + 6, ty + 4), (60, 80, 255), 1, cv2.LINE_AA)
                put_text(frame, warn_tag, (tx, ty), 0.38, (255, 255, 255), 2)
            elif self.elevation_px > 5.0 and self.is_tabletop_item and not self.is_wall_item:
                elev_tag = "ÜST YÜZEYDE"
                (tw, th), _ = get_text_size(elev_tag, 0.34, 1)
                tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
                ty = max(65, y1 - 8)
                cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (20, 55, 35), -1)
                put_text(frame, elev_tag, (tx, ty), 0.34, (120, 255, 180), 1)
            else:
                w_cm, d_cm, h_cm = self.get_metric_dimensions_cm(room)
                dim_tag = f"{w_cm}x{d_cm}x{h_cm} cm"
                (tw, th), _ = get_text_size(dim_tag, 0.33, 1)
                tx = max(6, min(w - tw - 10, int(self.pos[0]) - tw // 2))
                ty = max(65, y1 - 8)
                cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (20, 28, 38), -1)
                cv2.rectangle(frame, (tx - 5, ty - th - 3), (tx + tw + 5, ty + 3), (0, 210, 240), 1, cv2.LINE_AA)
                put_text(frame, dim_tag, (tx, ty), 0.33, (170, 240, 255), 1)

        # 2B Kuşbakışı Kat Planı modunda mimari CAD kutusu ve yön oku
        if is_plan_view and x2 > x1 and y2 > y1:
            if self.is_grabbed and self.is_colliding:
                box_col = (40, 60, 255)
            elif self.obstruction_warning:
                box_col = (40, 160, 255)
            elif self.is_grabbed:
                box_col = (0, 255, 255)
            else:
                box_col = (180, 210, 230)
            cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), box_col, 1, lineType=cv2.LINE_AA)

            cx, cy = int(self.pos[0]), int(self.pos[1])
            front_dx = -math.sin(rad_y)
            front_dy = -math.cos(rad_y)
            arrow_len = max(18, int(min(x2 - x1, y2 - y1) * 0.42))
            tip_x = int(cx + front_dx * arrow_len)
            tip_y = int(cy + front_dy * arrow_len)
            cv2.arrowedLine(frame, (cx, cy), (tip_x, tip_y), (0, 230, 255), 2, cv2.LINE_AA, tipLength=0.32)

            w_cm, d_cm, _ = self.get_metric_dimensions_cm(room)
            tag = f"{w_cm}x{d_cm}cm | {int(self.rotation_y) % 360}°"
            if self.obstruction_warning:
                tag = f"{self.obstruction_warning} ({w_cm}x{d_cm}cm)"
            (tw, th), _ = get_text_size(tag, 0.34, 1)
            tx = max(6, min(w - tw - 6, cx - tw // 2))
            ty = min(h - 8, y2 + 15)
            cv2.rectangle(frame, (tx - 4, ty - th - 3), (tx + tw + 4, ty + 3), (18, 24, 34), -1)
            put_text(frame, tag, (tx, ty), 0.34, (60, 175, 255) if self.obstruction_warning else (0, 230, 255), 1)

    def render(self, frame, draw_wireframe=False, top_down_mode=False, target_pitch=16.0, room_yaw=215.0, show_lock_badge=False, room=None, ambient_gain=1.0, ambient_tint=(1.0, 1.0, 1.0), draw_shadow=True, draw_badges=True):
        """Tek bir 3B mobilya modelini arka yüz eleme, gölge ve aydınlatma ile kare üzerine çizer."""
        if len(self.model.vertices) == 0 or len(self.model.faces) == 0:
            return

        R, Ry, Rx, cos_x, _, rad_y, eff_elev_y, is_plan_view, screen_pts = self._compute_frame_transform(
            frame.shape, top_down_mode=top_down_mode, target_pitch=target_pitch, room_yaw=room_yaw
        )

        rot_normals_room = self.model.face_normals @ Ry.T
        rot_normals_cam = rot_normals_room @ Rx.T

        visible_mask = rot_normals_cam[:, 2] >= -0.08
        visible_indices = np.nonzero(visible_mask)[0]
        if len(visible_indices) == 0:
            visible_indices = np.arange(len(self.model.faces))

        face_depths = (self.model.face_centroids @ R[2, :]) + 0.015 * self.model.face_normals[:, 1]
        vis_depths = face_depths[visible_indices]
        sorted_vis = visible_indices[np.argsort(vis_depths)]

        self._compute_shadow_and_footprint(frame, R, cos_x, eff_elev_y, is_plan_view, draw_shadow=draw_shadow)
        shaded_colors = self._shade_visible_faces(
            rot_normals_room, rot_normals_cam, sorted_vis,
            ambient_gain=ambient_gain, ambient_tint=ambient_tint,
        )

        draw_edges = draw_wireframe or self.is_grabbed
        if self.is_grabbed and self.is_colliding:
            wire_color = (40, 60, 255)
        elif self.is_grabbed:
            wire_color = (0, 255, 255)
        else:
            wire_color = (40, 40, 40)

        for i, face_idx in enumerate(sorted_vis):
            face = self.model.faces[face_idx]
            pts = screen_pts[face]
            col = (int(shaded_colors[i, 0]), int(shaded_colors[i, 1]), int(shaded_colors[i, 2]))
            cv2.fillPoly(frame, [pts], col, lineType=cv2.LINE_AA)
            if draw_edges:
                cv2.polylines(frame, [pts], isClosed=True, color=wire_color, thickness=1, lineType=cv2.LINE_AA)

        if draw_badges:
            self._draw_overlays_and_badges(frame, is_plan_view, rad_y, show_lock_badge=show_lock_badge, room=room)


def render_scene_items(
    frame,
    scene_items,
    top_down_mode=False,
    target_pitch=16.0,
    room_yaw=215.0,
    hovered_item=None,
    active_item=None,
    room=None,
    ambient_gain=1.0,
    ambient_tint=(1.0, 1.0, 1.0),
    ar_camera_mode=False,
):
    """
    Tüm sahne mobilyalarını nesneler arası 3B yüzey derinlik sıralamasıyla (Z-sort) çizer.
    2B kat planı veya geçiş karelerinde katmanlı tekil çizime döner.
    """
    if not scene_items:
        return

    if top_down_mode or any(it.rotation_x > 55.0 for it in scene_items):
        for it in sorted(scene_items, key=lambda x: (x.render_layer, float(x.pos[1]))):
            it.render(
                frame,
                top_down_mode=top_down_mode,
                target_pitch=target_pitch,
                room_yaw=room_yaw,
                show_lock_badge=(it == hovered_item or it == active_item),
                room=room,
                ambient_gain=ambient_gain,
                ambient_tint=ambient_tint,
            )
        return

    # 1. Katman 0: Önce zemindeki halılar
    for it in sorted((x for x in scene_items if x.render_layer == 0), key=lambda x: float(x.pos[1])):
        it.render(
            frame, top_down_mode=False, target_pitch=target_pitch,
            room_yaw=room_yaw, show_lock_badge=(it == hovered_item or it == active_item), room=room,
            ambient_gain=ambient_gain, ambient_tint=ambient_tint,
        )

    # 2. Katman 1 + Duvar eşyaları (ana grup) ve Katman 2 Masaüstü eşyalar (üst grup) hazırlığı
    batch_main = []
    batch_top = []
    cutaway_wall_items = []
    badge_queue = []
    base_pitch = float(target_pitch)
    fh, fw = frame.shape[:2]

    for it in scene_items:
        if it.render_layer == 0 or it.render_layer == 3:
            continue
        if len(it.model.vertices) == 0 or len(it.model.faces) == 0:
            continue
        if room is not None and not it.is_grabbed and room.is_wall_item_on_cutaway(it, top_down_mode=False, ar_camera_mode=ar_camera_mode, w=fw, h=fh):
            cutaway_wall_items.append(it)
            continue

        R, Ry, Rx, cos_x, sin_x, rad_y, eff_elev_y, is_plan_view, screen_pts = it._compute_frame_transform(
            frame.shape, top_down_mode=False, target_pitch=base_pitch, room_yaw=room_yaw
        )
        it._compute_shadow_and_footprint(frame, R, cos_x, eff_elev_y, is_plan_view, draw_shadow=True)

        rot_normals_room = it.model.face_normals @ Ry.T
        rot_normals_cam = rot_normals_room @ Rx.T
        visible_mask = rot_normals_cam[:, 2] >= -0.08
        visible_indices = np.nonzero(visible_mask)[0]
        if len(visible_indices) == 0:
            visible_indices = np.arange(len(it.model.faces))

        shaded_colors = it._shade_visible_faces(
            rot_normals_room, rot_normals_cam, visible_indices,
            ambient_gain=ambient_gain, ambient_tint=ambient_tint,
        )

        ground_off = it.get_ground_offset_y(top_down_mode=False, pitch_deg=base_pitch)
        gy_floor = float(it.pos[1]) + ground_off
        sin_p = max(1e-4, abs(sin_x))
        z_room_px = (gy_floor - 510.0) / sin_p
        y_world_px = (ground_off + eff_elev_y) / max(1e-4, cos_x)
        z_cam_item = sin_x * y_world_px + cos_x * z_room_px
        face_depths = z_cam_item + (it.model.face_centroids[visible_indices] @ R[2, :] + 0.015 * it.model.face_normals[visible_indices, 1]) * it.scale

        wire_color = (40, 60, 255) if (it.is_grabbed and it.is_colliding) else ((0, 255, 255) if it.is_grabbed else None)
        entry = (it, screen_pts, visible_indices, shaded_colors, face_depths, wire_color)
        if it.is_tabletop_item and not it.is_wall_item:
            batch_top.append(entry)
        else:
            batch_main.append(entry)
        badge_queue.append((it, is_plan_view, rad_y))

    for batch in (batch_main, batch_top):
        if not batch:
            continue
        all_depths = np.concatenate([e[4] for e in batch])
        poly_list = []
        color_list = []
        wire_list = []
        for it, screen_pts, visible_indices, shaded_colors, _, wire_color in batch:
            faces = it.model.faces
            for i, f_idx in enumerate(visible_indices):
                poly_list.append(screen_pts[faces[f_idx]])
                color_list.append((int(shaded_colors[i, 0]), int(shaded_colors[i, 1]), int(shaded_colors[i, 2])))
                wire_list.append(wire_color)

        order = np.argsort(all_depths, kind="mergesort")
        for idx in order:
            pts = poly_list[idx]
            cv2.fillPoly(frame, [pts], color_list[idx], lineType=cv2.LINE_AA)
            w_col = wire_list[idx]
            if w_col is not None:
                cv2.polylines(frame, [pts], isClosed=True, color=w_col, thickness=1, lineType=cv2.LINE_AA)

    for it, is_plan_view, rad_y in badge_queue:
        it._draw_overlays_and_badges(
            frame, is_plan_view, rad_y,
            show_lock_badge=(it == hovered_item or it == active_item), room=room,
        )

    # 2.5 Kesilmiş (cutaway) ön duvarda kalan duvar eşyalarını odayı kapatmaması için yarı saydam çiz
    for it in sorted(cutaway_wall_items, key=lambda x: float(x.pos[1])):
        it._compute_frame_transform(frame.shape, top_down_mode=False, target_pitch=base_pitch, room_yaw=room_yaw)
        x1, y1, x2, y2 = it.bounding_box
        rx1, ry1 = max(0, x1 - 4), max(0, y1 - 4)
        rx2, ry2 = min(fw, x2 + 4), min(fh, y2 + 4)
        if rx2 > rx1 and ry2 > ry1:
            roi_before = frame[ry1:ry2, rx1:rx2].copy()
            it.render(
                frame, top_down_mode=False, target_pitch=target_pitch,
                room_yaw=room_yaw, show_lock_badge=False, room=room,
                ambient_gain=ambient_gain, ambient_tint=ambient_tint,
                draw_shadow=False, draw_badges=False,
            )
            roi_after = frame[ry1:ry2, rx1:rx2]
            cv2.addWeighted(roi_after, 0.24, roi_before, 0.76, 0, roi_after)

    # 3. Katman 3: En üstte tavan eşyaları
    for it in sorted((x for x in scene_items if x.render_layer == 3), key=lambda x: float(x.pos[1])):
        it.render(
            frame, top_down_mode=False, target_pitch=target_pitch,
            room_yaw=room_yaw, show_lock_badge=(it == hovered_item or it == active_item), room=room,
            ambient_gain=ambient_gain, ambient_tint=ambient_tint,
        )
