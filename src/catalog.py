"""
Catalog Module
Dynamically discovers interior furniture assets in assets/models and matches with assets/2d,
filters out raw architectural building blocks (walls/floors/stairs/doorways),
formats natural Turkish names with full Unicode characters, categorizes them, and caches thumbnails.
"""

import os
import re
import cv2


# Structural room-building meshes excluded from the furniture catalog drawer
EXCLUDED_STRUCTURAL_IDS = {
    "doorway", "doorwayFront", "doorwayOpen",
    "floorCorner", "floorCornerRound", "floorFull", "floorHalf",
    "paneling",
    "stairs", "stairsCorner", "stairsOpen", "stairsOpenSingle",
    "wall", "wallCorner", "wallCornerRond", "wallDoorway",
    "wallDoorwayWide", "wallHalf", "wallWindow", "wallWindowSlide",
}

# Exact, natural Turkish names for all Kenney Furniture Pack models
EXACT_TURKISH_NAMES = {
    "bathroomCabinet": "Banyo Dolabı",
    "bathroomCabinetDrawer": "Çekmeceli Banyo Dolabı",
    "bathroomMirror": "Banyo Aynası",
    "bathroomSink": "Banyo Lavabosu",
    "bathroomSinkSquare": "Kare Banyo Lavabosu",
    "bathtub": "Küvet",
    "bear": "Peluş Ayı",
    "bedBunk": "İki Katlı Ranza",
    "bedDouble": "Çift Kişilik Yatak",
    "bedSingle": "Tek Kişilik Yatak",
    "bench": "Ahşap Bank",
    "benchCushion": "Minderli Bank",
    "benchCushionLow": "Alçak Minderli Bank",
    "bookcaseClosed": "Kapalı Kitaplık",
    "bookcaseClosedDoors": "Kapaklı Gardırop",
    "bookcaseClosedWide": "Geniş Kapalı Kitaplık",
    "bookcaseOpen": "Açık Kitaplık",
    "bookcaseOpenLow": "Alçak Açık Kitaplık",
    "books": "Kitap Grubu",
    "cabinetBed": "Yatak Başı Dolabı",
    "cabinetBedDrawer": "Çekmeceli Komodin",
    "cabinetBedDrawerTable": "Modern Komodin",
    "cabinetTelevision": "TV Ünitesi",
    "cabinetTelevisionDoors": "Kapaklı TV Ünitesi",
    "cardboardBoxClosed": "Kapalı Koli",
    "cardboardBoxOpen": "Açık Koli",
    "ceilingFan": "Tavan Vantilatörü",
    "chair": "Klasik Sandalye",
    "chairCushion": "Minderli Sandalye",
    "chairDesk": "Çalışma Koltuğu",
    "chairModernCushion": "Modern Berjer",
    "chairModernFrameCushion": "Ahşap Çerçeveli Berjer",
    "chairRounded": "Yuvarlak Hatlı Sandalye",
    "coatRack": "Duvar Askılığı",
    "coatRackStanding": "Ayaklı Portmanto",
    "computerKeyboard": "Bilgisayar Klavyesi",
    "computerMouse": "Bilgisayar Faresi",
    "computerScreen": "Monitör Ekran",
    "desk": "Çalışma Masası",
    "deskCorner": "Köşe Çalışma Masası",
    "dryer": "Kurutma Makinesi",
    "hoodLarge": "Geniş Davlumbaz",
    "hoodModern": "Modern Davlumbaz",
    "kitchenBar": "Mutfak Bar Tezgahı",
    "kitchenBarEnd": "Mutfak Bar Köşesi",
    "kitchenBlender": "Mutfak Blenderı",
    "kitchenCabinet": "Mutfak Alt Dolabı",
    "kitchenCabinetCornerInner": "Mutfak İç Köşe Dolabı",
    "kitchenCabinetCornerRound": "Yuvarlak Köşe Dolabı",
    "kitchenCabinetDrawer": "Çekmeceli Mutfak Dolabı",
    "kitchenCabinetUpper": "Mutfak Üst Dolabı",
    "kitchenCabinetUpperCorner": "Mutfak Üst Köşe Dolabı",
    "kitchenCabinetUpperDouble": "Çiftli Mutfak Üst Dolabı",
    "kitchenCabinetUpperLow": "Alçak Mutfak Üst Dolabı",
    "kitchenCoffeeMachine": "Kahve Makinesi",
    "kitchenFridge": "Buzdolabı",
    "kitchenFridgeBuiltIn": "Ankastre Buzdolabı",
    "kitchenFridgeLarge": "Geniş Çift Kapılı Buzdolabı",
    "kitchenFridgeSmall": "Mini Buzdolabı",
    "kitchenMicrowave": "Mikrodalga Fırın",
    "kitchenSink": "Evyeli Mutfak Tezgahı",
    "kitchenStove": "Fırınlı Ocak",
    "kitchenStoveElectric": "Elektrikli Ocak",
    "lampRoundFloor": "Yuvarlak Lambader",
    "lampRoundTable": "Yuvarlak Abajur",
    "lampSquareCeiling": "Kare Tavan Lambası",
    "lampSquareFloor": "Kare Lambader",
    "lampSquareTable": "Kare Masa Lambası",
    "lampWall": "Duvar Apliği",
    "laptop": "Dizüstü Bilgisayar",
    "loungeChair": "Dinlenme Koltuğu",
    "loungeChairRelax": "Konfor Dinlenme Koltuğu",
    "loungeDesignChair": "Tasarım Tekli Koltuk",
    "loungeDesignSofa": "Tasarım Kanepe",
    "loungeDesignSofaCorner": "Tasarım Köşe Koltuk",
    "loungeSofa": "Üçlü Kanepe",
    "loungeSofaCorner": "L Köşe Koltuk",
    "loungeSofaLong": "Uzun Salon Kanepesi",
    "loungeSofaOttoman": "Ayak Uzatma Pufu",
    "pillow": "Kırlent Yastık",
    "pillowBlue": "Mavi Kırlent",
    "pillowBlueLong": "Uzun Mavi Yastık",
    "pillowLong": "Uzun Yastık",
    "plantSmall1": "Küçük Sukulent",
    "plantSmall2": "Masa Çiçeği",
    "plantSmall3": "Yapraklı Küçük Bitki",
    "pottedPlant": "Büyük Saksı Bitkisi",
    "radio": "Nostaljik Radyo",
    "rugDoormat": "Kapı Paspası",
    "rugRectangle": "Dikdörtgen Halı",
    "rugRound": "Yuvarlak Halı",
    "rugRounded": "Oval Kenarlı Halı",
    "rugSquare": "Kare Halı",
    "shower": "Duşakabin",
    "showerRound": "Oval Duşakabin",
    "sideTable": "Yan Sehpa",
    "sideTableDrawers": "Çekmeceli Yan Sehpa",
    "speaker": "Kule Hoparlör",
    "speakerSmall": "Masaüstü Hoparlör",
    "stoolBar": "Bar Taburesi",
    "stoolBarSquare": "Kare Bar Taburesi",
    "table": "Yemek Masası",
    "tableCloth": "Örtülü Yemek Masası",
    "tableCoffee": "Orta Sehpa",
    "tableCoffeeGlass": "Cam Orta Sehpa",
    "tableCoffeeGlassSquare": "Kare Cam Sehpa",
    "tableCoffeeSquare": "Kare Orta Sehpa",
    "tableCross": "Çapraz Ayaklı Masa",
    "tableCrossCloth": "Örtülü Çapraz Masa",
    "tableGlass": "Cam Yemek Masası",
    "tableRound": "Yuvarlak Masa",
    "televisionAntenna": "Antenli Klasik TV",
    "televisionModern": "Modern Geniş Ekran TV",
    "televisionVintage": "Retro Televizyon",
    "toaster": "Ekmek Kızartma Makinesi",
    "toilet": "Klozet",
    "toiletSquare": "Modern Kare Klozet",
    "trashcan": "Çöp Kovası",
    "wallClock": "Duvar Saati",
    "wallPainting": "Modern Duvar Tablosu",
    "washer": "Çamaşır Makinesi",
    "washerDryerStacked": "Çamaşır & Kurutma Kulesi",
}

# Fallback word-by-word translations
TRANSLATIONS = {
    "chair": "Sandalye",
    "armchair": "Berjer",
    "sofa": "Kanepe",
    "couch": "Koltuk",
    "lounge": "Dinlenme Koltuğu",
    "oman": "Puf",
    "ottoman": "Puf",
    "bench": "Bank",
    "stool": "Tabure",
    "bar": "Bar",
    "table": "Masa",
    "desk": "Çalışma Masası",
    "coffee": "Sehpa",
    "side": "Yan",
    "lamp": "Lamba",
    "floor": "Ayaklı",
    "ceiling": "Tavan",
    "wall": "Duvar",
    "bed": "Yatak",
    "bunk": "Ranza",
    "bookcase": "Kitaplık",
    "cabinet": "Dolap",
    "wardrobe": "Gardırop",
    "drawer": "Çekmeceli",
    "drawers": "Çekmeceli",
    "television": "Televizyon",
    "plant": "Bitki",
    "potted": "Saksı",
    "rug": "Halı",
    "doormat": "Paspas",
    "cushion": "Minderli",
    "modern": "Modern",
    "glass": "Cam",
    "round": "Yuvarlak",
    "rounded": "Oval",
    "square": "Kare",
    "rectangle": "Dikdörtgen",
    "cross": "Çapraz",
    "cloth": "Örtülü",
    "doors": "Kapaklı",
    "open": "Açık",
    "closed": "Kapalı",
    "wide": "Geniş",
    "low": "Alçak",
    "single": "Tek Kişilik",
    "double": "Çift Kişilik",
    "corner": "Köşe",
    "inner": "İç",
    "upper": "Üst",
    "design": "Tasarım",
    "relax": "Konfor",
    "bathroom": "Banyo",
    "sink": "Lavabo",
    "mirror": "Ayna",
    "bathtub": "Küvet",
    "shower": "Duşakabin",
    "toilet": "Klozet",
    "kitchen": "Mutfak",
    "fridge": "Buzdolabı",
    "built": "Ankastre",
    "in": "",
    "stove": "Ocak",
    "electric": "Elektrikli",
    "microwave": "Mikrodalga",
    "blender": "Blender",
    "hood": "Davlumbaz",
    "toaster": "Ekmek Kızartma",
    "washer": "Çamaşır Makinesi",
    "dryer": "Kurutma",
    "stacked": "Kulesi",
    "speaker": "Hoparlör",
    "radio": "Radyo",
    "laptop": "Dizüstü Bilgisayar",
    "computer": "Bilgisayar",
    "screen": "Monitör",
    "keyboard": "Klavye",
    "mouse": "Fare",
    "pillow": "Yastık",
    "blue": "Mavi",
    "long": "Uzun",
    "small": "Küçük",
    "large": "Büyük",
    "trashcan": "Çöp Kovası",
    "coat": "Portmanto",
    "rack": "Askılık",
    "standing": "Ayaklı",
    "bear": "Peluş Ayı",
    "books": "Kitaplar",
    "fan": "Vantilatör",
}


def normalize_search_text(text):
    """Normalizes Turkish/Unicode text to lowercase ASCII for forgiving catalog search."""
    trans = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return str(text).translate(trans).lower().strip()


def format_turkish_name(raw_name):
    """Returns exact natural Turkish name or translates camelCase terms into Turkish."""
    if raw_name in EXACT_TURKISH_NAMES:
        return EXACT_TURKISH_NAMES[raw_name]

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
    """Classifies model name into interior categories."""
    lower = raw_name.lower()
    if any(k in lower for k in ['chair', 'sofa', 'lounge', 'couch', 'bench', 'stool']):
        return 'Koltuk & Oturma'
    elif any(k in lower for k in ['table', 'desk', 'sidetable']):
        return 'Masa & Çalışma'
    elif any(k in lower for k in ['bed', 'bookcase', 'cabinetbed', 'cabinettelevision', 'coatrack']):
        return 'Yatak & Dolap'
    elif any(k in lower for k in ['kitchen', 'bathroom', 'bathtub', 'shower', 'toilet', 'washer', 'dryer', 'hood', 'toaster']):
        return 'Mutfak & Banyo'
    else:
        return 'Aydınlatma & Dekor'


def determine_scale(raw_name):
    """Assigns realistic proportional 3D scale based on asset category."""
    lower = raw_name.lower()
    if 'bed' in lower and 'cabinet' not in lower:
        return 165.0
    elif any(k in lower for k in ['sofa', 'lounge', 'couch']):
        if 'chair' in lower or 'ottoman' in lower:
            return 125.0
        return 155.0
    elif 'table' in lower or 'desk' in lower:
        if 'coffee' in lower or 'side' in lower:
            return 115.0
        return 138.0
    elif 'chair' in lower or 'stool' in lower or 'bench' in lower:
        return 122.0
    elif 'lamp' in lower:
        if 'table' in lower or 'wall' in lower or 'ceiling' in lower:
            return 78.0
        return 142.0
    elif any(k in lower for k in ['plantsmall', 'pillow', 'radio', 'toaster', 'laptop', 'computer', 'books', 'bear', 'speakersmall', 'blender', 'coffeemachine', 'microwave', 'wallclock']):
        return 72.0
    elif 'wallpainting' in lower:
        return 108.0
    elif any(k in lower for k in ['sink', 'toilet', 'trashcan', 'cardboard']):
        return 98.0
    elif 'television' in lower:
        return 108.0
    elif 'bookcase' in lower or 'cabinet' in lower or 'wardrobe' in lower or 'fridge' in lower or 'shower' in lower or 'bathtub' in lower:
        if 'cabinetbed' in lower:
            return 75.0
        return 145.0
    elif 'rug' in lower:
        if 'doormat' in lower:
            return 95.0
        return 210.0
    return 130.0


class AssetCatalog:
    """Manages the complete dynamic asset catalog with thumbnail caching and filtering."""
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
        """Scans models directory dynamically, filters structural meshes, and pairs with 2D thumbnails."""
        if not os.path.exists(self.models_dir):
            return

        obj_files = sorted([f[:-4] for f in os.listdir(self.models_dir) if f.endswith('.obj')])

        for asset_id in obj_files:
            if asset_id in EXCLUDED_STRUCTURAL_IDS:
                continue

            obj_path = os.path.join(self.models_dir, f"{asset_id}.obj")
            icon_path = os.path.join(self.icons_dir, f"{asset_id}_SE.png")
            if not os.path.exists(icon_path):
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

    def get_items(self, category="TÜMÜ", query=""):
        """Returns items filtered by category and optional Turkish-tolerant search query."""
        if not category or category in ("TÜMÜ", "TUMU"):
            items = self.all_items
        else:
            items = [it for it in self.all_items if it["category"] == category]

        q_norm = normalize_search_text(query)
        if not q_norm:
            return items

        tokens = q_norm.split()
        matched = []
        for it in items:
            haystack = normalize_search_text(f"{it['name']} {it['id']} {it['category']}")
            if all(tok in haystack for tok in tokens):
                matched.append(it)
        return matched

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
