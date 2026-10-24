"""
Catalog Module
Dynamically discovers all 140 furniture assets in assets/models and matches with assets/2d,
formats user-friendly Turkish names, categorizes them, and provides lazy thumbnail caching.
"""

import os
import re
import cv2


# Common keyword translations for Kenney Furniture assets
TRANSLATIONS = {
    "chair": "Sandalye",
    "armchair": "Berjer",
    "sofa": "Kanepe",
    "couch": "Koltuk",
    "lounge": "Dinlenme Koltugu",
    "bench": "Bank",
    "stool": "Tabure",
    "table": "Masa",
    "desk": "Calisma Masasi",
    "coffee": "Sehpa",
    "lamp": "Lamba",
    "floor": "Ayakli",
    "ceiling": "Tavan",
    "wall": "Duvar",
    "bed": "Yatak",
    "bunk": "Ranza",
    "bookcase": "Kitaplik",
    "cabinet": "Dolap",
    "wardrobe": "Gardirob",
    "drawer": "Cekmece",
    "television": "Televizyon",
    "plant": "Bitki",
    "potted": "Saksi",
    "rug": "Hali",
    "cushion": "Minderli",
    "modern": "Modern",
    "glass": "Cam",
    "round": "Yuvarlak",
    "square": "Kare",
    "cross": "Capraz",
    "doors": "Kapili",
    "wide": "Genis",
    "low": "Alcak",
    "single": "Tek Kisilik",
    "double": "Cift Kisilik",
    "corner": "Kose",
    "design": "Tasarim",
    "relax": "Konfor",
    "bathroom": "Banyo",
    "sink": "Lavabo",
    "mirror": "Ayna",
    "bathtub": "Kuvet",
    "shower": "Dus",
    "toilet": "Klozet",
    "kitchen": "Mutfak",
    "fridge": "Buzdolabi",
    "stove": "Ocak",
    "toaster": "Ekmek Kizartma",
    "washer": "Camasir Makinesi",
    "dryer": "Kurutma",
    "speaker": "Hoparlor",
    "radio": "Radyo",
    "laptop": "Dizustu Bilgisayar",
    "pillow": "Yastik",
    "trashcan": "Cop Kovasi",
    "stairs": "Merdiven"
}


def format_turkish_name(raw_name):
    """Splits camelCase and translates known terms into natural Turkish."""
    # Split camelCase into words
    words = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+', raw_name)
    if not words:
        return raw_name

    translated_words = []
    for w in words:
        w_lower = w.lower()
        if w_lower in TRANSLATIONS:
            translated_words.append(TRANSLATIONS[w_lower])
        else:
            translated_words.append(w.capitalize())

    return " ".join(translated_words)


def determine_category(raw_name):
    """Classifies model name into one of 5 interior categories."""
    lower = raw_name.lower()
    if any(k in lower for k in ['chair', 'sofa', 'lounge', 'couch', 'bench', 'stool']):
        return 'Koltuk & Kanepe'
    elif any(k in lower for k in ['table', 'desk', 'sidetable']):
        return 'Masa & Sehpa'
    elif 'lamp' in lower:
        return 'Aydinlatma'
    elif any(k in lower for k in ['bed', 'bookcase', 'cabinet', 'wardrobe']):
        return 'Yatak & Dolap'
    else:
        return 'Dekor & Diger'


def determine_scale(raw_name):
    """Assigns realistic proportional 3D scale based on asset category."""
    lower = raw_name.lower()
    if 'bed' in lower:
        return 165.0
    elif any(k in lower for k in ['sofa', 'lounge', 'couch']):
        return 155.0
    elif 'table' in lower or 'desk' in lower:
        return 135.0
    elif 'chair' in lower or 'stool' in lower or 'bench' in lower:
        return 125.0
    elif 'lamp' in lower:
        return 145.0
    elif any(k in lower for k in ['plant', 'pillow', 'radio', 'toaster', 'laptop', 'sink', 'toilet']):
        return 100.0
    elif 'television' in lower or 'bookcase' in lower or 'cabinet' in lower or 'wardrobe' in lower:
        return 145.0
    elif 'rug' in lower:
        return 210.0
    return 135.0


class AssetCatalog:
    """Manages the complete dynamic asset catalog with thumbnail caching and filtering."""
    CATEGORIES = [
        "TUMU",
        "Koltuk & Kanepe",
        "Masa & Sehpa",
        "Aydinlatma",
        "Yatak & Dolap",
        "Dekor & Diger"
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
        """Scans models directory dynamically and pairs with matching 2D thumbnails."""
        if not os.path.exists(self.models_dir):
            return

        obj_files = sorted([f[:-4] for f in os.listdir(self.models_dir) if f.endswith('.obj')])

        for asset_id in obj_files:
            obj_path = os.path.join(self.models_dir, f"{asset_id}.obj")
            icon_path = os.path.join(self.icons_dir, f"{asset_id}_SE.png")
            if not os.path.exists(icon_path):
                # Try fallback without _SE
                icon_path = os.path.join(self.icons_dir, f"{asset_id}.png")

            name = format_turkish_name(asset_id)
            category = determine_category(asset_id)
            scale = determine_scale(asset_id)

            self.all_items.append({
                "id": asset_id,
                "name": name,
                "category": category,
                "obj_path": obj_path,
                "icon_path": icon_path if os.path.exists(icon_path) else None,
                "scale": scale
            })

    def get_items(self, category="TUMU"):
        """Returns items filtered by category."""
        if category == "TUMU" or not category:
            return self.all_items
        return [it for it in self.all_items if it["category"] == category]

    def get_thumbnail(self, item, size=(58, 58)):
        """Returns cached resized thumbnail image with alpha channel."""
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
