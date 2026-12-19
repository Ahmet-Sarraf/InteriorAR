"""Mobilya özellikleri, konum, ölçüler, kayıt ve çarpışma."""

import os
import math
import numpy as np
from src.furniture_render import FurnitureRender
from src.obj_model import OBJModel as OBJModel, get_cached_model
from src.scene_render import render_scene_items as render_scene_items

# Masa, sehpa, tezgah veya yatak gibi destek yüzeylerinin üzerine konulabilen küçük eşya anahtar kelimeleri
TABLETOP_KEYWORDS = (
    "laptop", "computerscreen", "computerkeyboard", "computermouse",
    "books", "lamproundtable", "lampsquaretable", "toaster",
    "kitchencoffeemachine", "kitchenblender", "kitchenmicrowave",
    "radio", "speakersmall", "plantsmall", "pillow", "bear",
    "televisionantenna", "televisionmodern", "televisionvintage",
    "vase", "plate", "fork", "knife", "spoon", "toiletpaper",
    "lightdesk", "houseplant8",
)

# Üzerine masaüstü eşya yerleştirilebilen destek yüzeyi sağlayıcı mobilyalar
SURFACE_PROVIDER_KEYWORDS = (
    "table", "desk", "sidetable", "cabinettelevision", "cabinetbed",
    "kitchenbar", "kitchensink", "kitchenstove", "kitchencabinet",
    "kitchenoven", "kitchen1drawers", "kitchen2drawers", "kitchen3drawers",
    "bed", "loungesofa", "loungedesignsofa", "fpsofa", "uhicouch",
    "bookcaseopenlow", "shelfsmall", "nightstand", "uhidrawer", "fireplace",
    "bench", "bathroomcabinet", "washer", "washingmachine", "dryer", "kitchenfridgesmall",
)

# Varsayılan olarak duvar yüzeyine monte edilen eşyalar
WALL_MOUNT_KEYWORDS = (
    "lampwall", "bathroommirror", "hoodlarge", "hoodmodern",
    "kitchencabinetupper", "wallclock", "wallpainting", "clock",
    "painting", "walldecor", "curtains", "bathroomtowel",
)

# Varsayılan olarak tavandan sarkan/asılı eşyalar (en üst çizim katmanı)
CEILING_MOUNT_KEYWORDS = (
    "ceilingfan", "lampsquareceiling",
    "lightceiling", "lightchandelier", "lightcube", "lighticosahedron", "lightsmall",
)


class FurnitureItem(FurnitureRender):
    """
    3B izometrik stüdyoya yerleştirilen etkileşimli mobilya nesnesi.
    Masaüstü istifleme, duvar montajı, çarpışma kontrolü ve JSON serileştirmeyi destekler.
    """

    def __init__(self, name, obj_path, initial_pos=(320, 320), initial_scale=250.0):
        self.name = name
        self.obj_path = obj_path
        self.model = get_cached_model(obj_path)
        self.pos = np.array(initial_pos, dtype=np.float32)  # (x, y) ekran pikseli
        self.scale = float(initial_scale)                   # piksel ölçeği
        self.rotation_y = 215.0
        self.rotation_x = 16.0
        self.custom_color = None                            # ana materyal için (B, G, R) renk geçersiz kılması
        self.is_grabbed = False
        self.is_colliding = False
        self.obstruction_warning = None
        self.is_locked = False
        self.bounding_box = (0, 0, 0, 0)                    # (x1, y1, x2, y2) görsel ekran sınırları
        self.footprint_box = (0, 0, 0, 0)                   # (fx1, fy1, fx2, fy2) zemin taban izi sınırları

        # Dosya adına göre eşyanın yerleştirme sınıfını (zemin, masaüstü, duvar, tavan, destek yüzeyi) belirle
        base_fname = os.path.splitext(os.path.basename(obj_path))[0].lower()
        self.asset_id = base_fname
        self.is_floor_item = (
            'rug' in base_fname
            or 'carpet' in base_fname
            or (base_fname.startswith('floor') and 'lamp' not in base_fname)
        )
        self.is_tabletop_item = (
            base_fname == "books"
            or (
                any(k in base_fname for k in TABLETOP_KEYWORDS if k != "books")
                and "bookcase" not in base_fname
                and "bookshelf" not in base_fname
            )
        )
        self._default_wall_item = any(k in base_fname for k in WALL_MOUNT_KEYWORDS) or (base_fname == "coatrack")
        self.is_wall_item = self._default_wall_item
        self.is_ceiling_item = any(k in base_fname for k in CEILING_MOUNT_KEYWORDS)
        self.is_surface_provider = (
            not self.is_tabletop_item
            and not self.is_floor_item
            and any(k in base_fname for k in SURFACE_PROVIDER_KEYWORDS)
            and "upper" not in base_fname
            and "stacked" not in base_fname
            and "chair" not in base_fname
        )

        # Tavan ve duvar eşyalarına başlangıç görsel yüksekliği (piksel) ata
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

    def get_ground_offset_y(self, pitch_deg=16.0):
        """3B merkezden zemin temas noktasına (y = -dy/2) düşey ekran piksel farkını döner."""
        if self.is_floor_item or not hasattr(self.model, "dimensions"):
            return 0.0
        dy = float(self.model.dimensions[1])
        return 0.5 * dy * self.scale * math.cos(math.radians(float(pitch_deg)))

    def get_metric_dimensions_cm(self, room=None):
        """Oda boyutuna göre kalibre edilmiş fiziksel (genişlik, derinlik, yükseklik) cm ölçüsünü döner."""
        dx, dy, dz = getattr(self.model, "dimensions", (0.7, 0.7, 0.7))
        cm_per_px = room.get_cm_per_3d_px() if room is not None else 0.80
        w_cm = max(10, int(round(float(dx) * float(self.scale) * cm_per_px)))
        d_cm = max(10, int(round(float(dz) * float(self.scale) * cm_per_px)))
        h_cm = max(10, int(round(float(dy) * float(self.scale) * cm_per_px)))
        return w_cm, d_cm, h_cm

    def get_surface_height_px(self, pitch_deg=16.0):
        """Masaüstü eşyaların yerleştirileceği gerçek 3B üst destek yüzeyi piksel yüksekliğini döner."""
        if not hasattr(self.model, "dimensions"):
            return 36.0
        dy = float(self.model.dimensions[1])
        cos_p = math.cos(math.radians(float(pitch_deg)))
        # Mobilya tipine göre kullanılabilir üst yüzey oranı (örn. koltuk sırtlığı toplam yüksekliği artırır)
        aid = self.asset_id
        if ("sofa" in aid and "ottoman" not in aid) or aid in ("bench", "benchcushion"):
            h_ratio = 0.52
        elif "bedbunk" in aid:
            h_ratio = 0.88
        elif "bed" in aid and "cabinet" not in aid:
            h_ratio = 0.62
        elif any(k in aid for k in ("kitchencabinet", "kitchensink", "kitchenstove")):
            h_ratio = 0.93
        else:
            h_ratio = 0.98
        return max(14.0, dy * float(self.scale) * cos_p * h_ratio)

    def get_floor_footprint_rect(self, pitch_deg=16.0):
        """Eşyanın zemin düzlemindeki (Y=0) taban izi dikdörtgenini (x1, y1, x2, y2) döner."""
        fx1, fy1, fx2, fy2 = self.get_footprint_rect()
        g_off = self.get_ground_offset_y(pitch_deg=pitch_deg)
        return (fx1, fy1 + g_off, fx2, fy2 + g_off)

    def get_top_surface_rect(self, pitch_deg=16.0):
        """Yüzey sağlayıcı mobilyanın ekranda görünen üst tabla dikdörtgenini (x1, y1, x2, y2) döner."""
        fx1, fy1, fx2, fy2 = self.get_floor_footprint_rect(pitch_deg=pitch_deg)
        surf_h = self.get_surface_height_px(pitch_deg=pitch_deg)
        return (fx1, fy1 - surf_h, fx2, fy2 - surf_h)

    def get_visual_anchor_y(self):
        """İmleçle tutma/taşıma için eşyanın ekrandaki görsel merkez Y koordinatını döner."""
        if self.is_wall_item or self.is_tabletop_item:
            return float(self.pos[1]) - float(self.elevation_px)
        return float(self.pos[1])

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
            "custom_color": list(self.custom_color) if self.custom_color is not None else None,
        }

    @classmethod
    def from_dict(cls, data, models_dir):
        """Sözlük verisinden FurnitureItem nesnesini geri yükler."""
        obj_path = os.path.join(models_dir, data["obj_file"])
        item = cls(
            data["name"],
            obj_path,
            initial_pos=tuple(data["pos"]),
            initial_scale=float(data["scale"]),
        )
        item.rotation_y = float(data.get("rotation_y", 215.0))
        item.rotation_x = 16.0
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

    def contains_point(self, pt, pad=8):
        """Verilen 2B ekran noktasının (x, y) eşyanın etkileşim sınırları içinde olup olmadığını döner."""
        if pt is None:
            return False
        x, y = pt
        x1, y1, x2, y2 = self.bounding_box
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
        if any("chair" in x or "stool" in x for x in pair_ids) and any("desk" in x or "table" in x or "bar" in x for x in pair_ids):
            return False
        if any("cabinetbed" in x or "sidetable" in x or "nightstand" in x for x in pair_ids) and any("bed" in x for x in pair_ids):
            return False
        if any("ottoman" in x for x in pair_ids) and any("sofa" in x or "lounge" in x for x in pair_ids):
            return False

        # Taban izi kutularını shrink katsayısıyla hafifçe daraltarak yan yana bitişik yerleşime tolerans tanı
        ax1, ay1, ax2, ay2 = self.get_footprint_rect()
        bx1, by1, bx2, by2 = other.get_footprint_rect()

        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        aw, ah = (ax2 - ax1) * 0.5 * shrink, (ay2 - ay1) * 0.5 * shrink
        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        bw, bh = (bx2 - bx1) * 0.5 * shrink, (by2 - by1) * 0.5 * shrink

        return (abs(acx - bcx) < (aw + bw)) and (abs(acy - bcy) < (ah + bh))

    def update_transform(self, delta_x=0, delta_y=0, delta_scale=0, delta_rot=0):
        """Eşyanın ekran konumunu, sınırlandırılmış ölçeğini (28..350) ve Y ekseni dönüş açısını günceller."""
        self.pos[0] += delta_x
        self.pos[1] += delta_y
        self.scale = max(28.0, min(350.0, self.scale + delta_scale))
        self.rotation_y = (self.rotation_y + delta_rot) % 360.0
