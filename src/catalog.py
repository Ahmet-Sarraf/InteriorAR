"""
Mobilya Katalog Modülü
assets/models altındaki 3B mobilya modellerini dinamik olarak tarar, duvar/zemin gibi
yapısal blokları eler, Türkçe isim/kategori/ölçek atar ve 2B küçük resimleri önbellekler.
"""

import json
import os
import re
import cv2


# Mobilya çekmecesinden hariç tutulan yapısal oda/duvar blokları
EXCLUDED_STRUCTURAL_IDS = {
    "doorway", "doorwayFront", "doorwayOpen",
    "floorCorner", "floorCornerRound", "floorFull", "floorHalf",
    "paneling",
    "stairs", "stairsCorner", "stairsOpen", "stairsOpenSingle",
    "wall", "wallCorner", "wallCornerRond", "wallDoorway",
    "wallDoorwayWide", "wallHalf", "wallWindow", "wallWindowSlide",
}


def _load_catalog_translations():
    """assets/catalog_tr.json dosyasından Türkçe eşya adları ve kelime sözlüğünü yükler."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json_path = os.path.join(base_dir, "assets", "catalog_tr.json")
    if not os.path.exists(json_path):
        return {}, {}
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("exact_names", {}), data.get("word_translations", {})


EXACT_TURKISH_NAMES, TRANSLATIONS = _load_catalog_translations()


def format_turkish_name(raw_name):
    """Model kimliği için doğrudan Türkçe karşılığı döner veya camelCase kelimeleri çevirir."""
    if raw_name in EXACT_TURKISH_NAMES:
        return EXACT_TURKISH_NAMES[raw_name]

    # camelCase, kısaltma ve sayı parçalarını ayırarak kelime bazlı Türkçe karşılık üret
    words = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+', raw_name)
    if not words:
        return raw_name

    translated_words = []
    for w in words:
        w_lower = w.lower()
        if w_lower in TRANSLATIONS:
            val = TRANSLATIONS[w_lower]
            if val:
                translated_words.append(val)
        else:
            translated_words.append(w.capitalize())

    return " ".join(translated_words)


def determine_category(raw_name):
    """Model adını iç mimari kategorilerinden birine sınıflandırır."""
    # Öncelik sırası önemlidir: örn. mutfak masaları 'Mutfak & Banyo', çalışma lambaları 'Aydınlatma & Dekor' altına düşer
    lower = raw_name.lower()
    if any(k in lower for k in ('chair', 'sofa', 'lounge', 'couch', 'bench', 'stool')):
        return 'Koltuk & Oturma'
    if any(k in lower for k in (
        'kitchen', 'bathroom', 'bathtub', 'shower', 'toilet', 'washer', 'dryer',
        'hood', 'toaster', 'oven', 'plate', 'fork', 'knife', 'spoon',
    )):
        return 'Mutfak & Banyo'
    if 'lamp' in lower or 'light' in lower:
        return 'Aydınlatma & Dekor'
    if any(k in lower for k in (
        'bed', 'bookcase', 'bookshelf', 'closet', 'nightstand', 'shelf',
        'drawer', 'cabinetbed', 'cabinettelevision', 'coatrack',
    )):
        return 'Yatak & Dolap'
    if any(k in lower for k in ('table', 'desk', 'sidetable')):
        return 'Masa & Çalışma'
    return 'Aydınlatma & Dekor'


def determine_scale(raw_name):
    """Model türüne göre orantılı varsayılan 3B piksel ölçeği atar."""
    # OBJ modelleri birim küpe normalize edildiği için gerçek hayattaki göreceli boyutlar burada piksel ölçeğiyle verilir
    lower = raw_name.lower()
    if 'lamp' in lower:
        return 78.0 if any(k in lower for k in ('table', 'wall', 'ceiling')) else 142.0
    if 'light' in lower:
        if 'desk' in lower:
            return 68.0
        if any(k in lower for k in ('floor', 'stand')):
            return 142.0
        if 'chandelier' in lower:
            return 132.0
        if any(k in lower for k in ('icosahedron2', 'ceiling4', 'ceiling5')):
            return 112.0
        return 84.0
    if 'cabinetbed' in lower or 'nightstand' in lower:
        return 75.0
    if 'bed' in lower and 'cabinet' not in lower:
        return 175.0 if 'king' in lower else 165.0
    if any(k in lower for k in ('sofa', 'lounge', 'couch')):
        if any(k in lower for k in ('chair', 'ottoman', 'small')) or lower == 'fpsofa':
            return 125.0
        if any(k in lower for k in ('large', 'long', 'couchl')):
            return 165.0
        return 150.0
    if 'table' in lower or 'desk' in lower:
        if 'roundsmall' in lower or 'coffee' in lower or 'side' in lower:
            return 108.0
        return 142.0
    if any(k in lower for k in ('chair', 'stool', 'bench')):
        return 122.0
    if any(k in lower for k in ('computermouse', 'fork', 'knife', 'spoon')):
        return 34.0
    if any(k in lower for k in ('plate', 'toiletpaper')):
        return 42.0
    if lower == 'books' or any(k in lower for k in ('plantsmall', 'speakersmall', 'toaster', 'blender', 'radio', 'bear', 'houseplant8')):
        return 52.0
    if any(k in lower for k in ('coffeemachine', 'pillow', 'computerkeyboard', 'vase')):
        return 60.0
    if any(k in lower for k in ('laptop', 'computer', 'microwave', 'wallclock', 'towel')):
        return 68.0
    if 'curtains' in lower:
        return 162.0 if 'double' in lower else 138.0
    if 'fireplace' in lower:
        return 155.0
    if 'wallpainting' in lower or 'mirror' in lower:
        return 104.0
    if 'uhikitchen' in lower:
        return 145.0
    if any(k in lower for k in ('sink', 'toilet', 'trashcan', 'cardboard')):
        return 98.0
    if 'television' in lower:
        return 108.0
    if 'shelfsmall' in lower:
        return 118.0
    if 'drawer' in lower and 'kitchen' not in lower:
        return 126.0
    if any(k in lower for k in ('closet', 'bookcase', 'bookshelf', 'shelflarge', 'shelf1', 'shelf2')):
        return 154.0
    if any(k in lower for k in ('cabinet', 'wardrobe', 'fridge', 'shower', 'bathtub', 'oven', 'washingmachine')):
        return 145.0
    if any(k in lower for k in ('houseplant', 'fpplant')):
        return 112.0
    if 'rug' in lower or 'carpet' in lower:
        return 95.0 if 'doormat' in lower else 210.0
    return 130.0


class AssetCatalog:
    """Önizleme önbellekli ve kategori/arama filtreli dinamik mobilya kataloğunu yönetir."""

    CATEGORIES = [
        "TÜMÜ",
        "Koltuk & Oturma",
        "Masa & Çalışma",
        "Yatak & Dolap",
        "Mutfak & Banyo",
        "Aydınlatma & Dekor"
    ]

    def __init__(self, assets_dir=None):
        if assets_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            assets_dir = os.path.join(base_dir, "assets")

        self.models_dir = os.path.join(assets_dir, "models")
        self.icons_dir = os.path.join(assets_dir, "2d")
        self.all_items = []
        self._icon_cache = {}
        self._scan_assets()

    def _scan_assets(self):
        """Modeller klasörünü tarar, yapısal blokları eler ve 2B ikonlarla eşleştirir."""
        if not os.path.exists(self.models_dir):
            return

        obj_files = sorted(f[:-4] for f in os.listdir(self.models_dir) if f.endswith('.obj'))
        for asset_id in obj_files:
            if asset_id in EXCLUDED_STRUCTURAL_IDS:
                continue

            # Kenney izometrik 2B paketinde güneydoğu (_SE) açısı tercih edilir, yoksa düz ad denenir
            obj_path = os.path.join(self.models_dir, f"{asset_id}.obj")
            icon_path = os.path.join(self.icons_dir, f"{asset_id}_SE.png")
            if not os.path.exists(icon_path):
                icon_path = os.path.join(self.icons_dir, f"{asset_id}.png")

            self.all_items.append({
                "id": asset_id,
                "name": format_turkish_name(asset_id),
                "category": determine_category(asset_id),
                "obj_path": obj_path,
                "icon_path": icon_path if os.path.exists(icon_path) else None,
                "scale": determine_scale(asset_id)
            })

    def get_items(self, category="TÜMÜ"):
        """Seçili kategoriye göre mobilyaları filtreler."""
        if not category or category in ("TÜMÜ", "TUMU"):
            return self.all_items
        return [it for it in self.all_items if it["category"] == category]

    def get_thumbnail(self, item, size=(58, 58)):
        """Alfa kanallı, boyutlandırılmış ve önbellekli 2B küçük resmi döner."""
        asset_id = item["id"]
        if asset_id in self._icon_cache:
            return self._icon_cache[asset_id]

        icon_path = item.get("icon_path")
        if icon_path and os.path.exists(icon_path):
            img = cv2.imread(icon_path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                self._icon_cache[asset_id] = resized
                return resized

        self._icon_cache[asset_id] = None
        return None
