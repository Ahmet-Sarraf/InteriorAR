"""
Ev Paketi Yönetim Modülü
Her ev paketini kendi klasöründe (designs/packages/<package_id>/) saklar;
her paket 6 standart odanın tamamını bağımsız tasarım dosyalarıyla barındırır.
"""

import json
import os
import re
import time
from src.room import VirtualRoom
from src.templates import SceneHistory


class HousePackageManager:
    """Çoklu ev paketlerini oluşturma, listeleme ve oda tasarım özetlerini okuma yöneticisi."""

    def __init__(self, base_dir):
        """Proje kök dizinini alır ve ev paketlerinin saklanacağı klasör yolunu hazırlar."""
        self.base_dir = base_dir
        self.packages_dir = os.path.join(base_dir, "designs", "packages")

    def _meta_path(self, package_id):
        """Belirtilen ev paketine ait meta.json dosyasının tam yolunu döner."""
        return os.path.join(self.packages_dir, package_id, "meta.json")

    def _next_package_number(self):
        """Hem klasör adlarındaki (ev_NNN) hem meta.json içindeki en yüksek numarayı bularak sıradaki benzersiz numarayı üretir."""
        if not os.path.exists(self.packages_dir):
            return 1
        max_num = 0
        for entry in os.listdir(self.packages_dir):
            full = os.path.join(self.packages_dir, entry)
            if not os.path.isdir(full):
                continue
            m = re.match(r"^ev_(\d+)$", entry)
            if m:
                max_num = max(max_num, int(m.group(1)))
            meta = self._read_meta_raw(entry)
            if meta:
                num = meta.get("number")
                if isinstance(num, int):
                    max_num = max(max_num, num)
        return max_num + 1

    def _read_meta_raw(self, package_id):
        """Paketin meta.json içeriğini güvenli biçimde okur; dosya yoksa veya bozuksa None döner."""
        mpath = self._meta_path(package_id)
        if not os.path.exists(mpath):
            return None
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

    def _build_package_info(self, package_id, meta=None):
        """Paket üst verisini 6 odanın diskteki güncel kayıt ve eşya özetleriyle birleştirip kart verisi oluşturur."""
        meta = meta if meta is not None else (self._read_meta_raw(package_id) or {})
        room_presets = VirtualRoom.get_presets()
        designed_rooms = []
        room_item_counts = {}
        total_items = 0

        for preset in room_presets:
            rid = preset["id"]
            rinfo = self.get_room_saved_info(package_id, rid)
            if rinfo["saved"]:
                designed_rooms.append(rid)
                room_item_counts[rid] = rinfo["item_count"]
                total_items += rinfo["item_count"]
            else:
                room_item_counts[rid] = 0

        return {
            "id": package_id,
            "number": int(meta.get("number", 0) or 0),
            "name": meta.get("name") or package_id,
            "created_at": meta.get("created_at", ""),
            "updated_at": meta.get("updated_at") or meta.get("created_at", ""),
            "created_ts": float(meta.get("created_ts", 0.0) or 0.0),
            "designed_rooms": designed_rooms,
            "designed_count": len(designed_rooms),
            "total_rooms": len(room_presets),
            "room_item_counts": room_item_counts,
            "total_items": total_items,
        }

    def create_package(self, name=None):
        """6 odanın tamamına sahip yeni bir ev paketi oluşturur; eski paketlere dokunmaz."""
        os.makedirs(self.packages_dir, exist_ok=True)
        num = self._next_package_number()
        package_id = f"ev_{num:03d}"
        # Aynı kimlikli klasör manuel oluşturulmuşsa çakışmayacak ilk boş numaraya ilerle
        while os.path.exists(os.path.join(self.packages_dir, package_id)):
            num += 1
            package_id = f"ev_{num:03d}"

        pkg_dir = os.path.join(self.packages_dir, package_id)
        os.makedirs(pkg_dir, exist_ok=True)

        now_ts = time.time()
        now_str = time.strftime("%Y-%m-%d %H:%M")
        meta = {
            "id": package_id,
            "number": num,
            "name": name or f"Ev Paketi {num}",
            "created_at": now_str,
            "updated_at": now_str,
            "created_ts": now_ts,
            "room_ids": [p["id"] for p in VirtualRoom.get_presets()],
        }
        with open(self._meta_path(package_id), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        return self._build_package_info(package_id, meta=meta)

    def get_package(self, package_id):
        """Verilen kimliğe sahip ev paketi bilgilerini döner; yoksa None."""
        if not package_id:
            return None
        pkg_dir = os.path.join(self.packages_dir, package_id)
        if not os.path.isdir(pkg_dir):
            return None
        return self._build_package_info(package_id)

    def list_packages(self):
        """Tüm mevcut ev paketlerini en yeniden en eskiye sıralı olarak döner."""
        if not os.path.exists(self.packages_dir):
            return []
        packages = []
        for entry in os.listdir(self.packages_dir):
            full = os.path.join(self.packages_dir, entry)
            if not os.path.isdir(full):
                continue
            if not os.path.exists(self._meta_path(entry)):
                continue
            packages.append(self._build_package_info(entry))

        # Önce oluşturulma zamanına, eşitse paket numarası ve kimliğine göre tersten sırala
        packages.sort(key=lambda p: (p["created_ts"], p["number"], p["id"]), reverse=True)
        return packages

    def touch_package(self, package_id):
        """Bir oda kaydedildiğinde paketin son güncelleme zamanını yeniler."""
        meta = self._read_meta_raw(package_id)
        if meta is None:
            return
        meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M")
        try:
            with open(self._meta_path(package_id), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
        except OSError:
            pass

    def get_room_saved_info(self, package_id, room_id):
        """Paketteki belirli bir odanın kayıt durumunu ve eşya sayısını döner."""
        return SceneHistory.read_saved_summary(self.base_dir, room_id, package_id=package_id)
