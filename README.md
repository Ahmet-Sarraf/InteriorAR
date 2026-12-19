# InteriorAR Studio 🛋️
### Yalnızca El Hareketleriyle Kontrol Edilen 3B İç Mekan Tasarım Stüdyosu

Bu proje, herhangi bir fiziksel fare veya klavye kısayolu kullanmadan, yalnızca **doğal el hareketleri ve web kamerası** ile 3B mobilyaları çoklu ev paketleri ve 6 farklı sanal oda profili içinde yerleştirmeyi, boyutlandırmayı, döndürmeyi, özelleştirmeyi ve kaydetmeyi sağlayan bir bilgisayarlı görü uygulamasıdır.

---

## 🚀 Temel Özellikler

1. **Çoklu Ev Paketleri & 6 Oda Profili:**
   * **Ana Sayfa (Ev Paketleri):** Sınırsız sayıda ev paketi (`Ev Paketi 1`, `Ev Paketi 2`, ...) oluşturulabilir; her paket kendi klasöründe bağımsız saklanır.
   * **6 Bağımsız Oda Profili:** Geniş Salon, Orta Salon, Yatak Odası, Çalışma Odası, Mutfak ve Banyo; her biri kendine özgü metrik boyut, zemin dokusu, duvar stili, pencere/kapı mimarisi ve başlangıç eşyasıyla gelir.
   * **Oto-Kayıtlı Oda Çıkışı:** Sol alt `ODADAN ÇIK` butonunda `2.0 sn` bekleyerek mevcut oda otomatik kaydedilir ve paket odalarına dönülür.
2. **Tamamen El Odaklı Çift El Kontrolü (Hava Faresi):**
   * **One-Euro Filter (1€ Filter):** El sabitken titreşimi sıfırlar, hızlı hareketlerde gecikmesiz takip sunar.
   * **Düşük Işık CLAHE İyileştirmesi:** Karanlık ortamlarda CIE LAB L-kanalına adaptif kontrast eşitleme uygulanarak el takibi kararlı tutulur.
   * **Sağ El:** İmleç hareketi, sabit çimdikle mobilya tutma/taşıma/bırakma, üst butonları ve çekmeceyi yönetme, eşya üzerinde bekleyerek palet menüsünü açma.
   * **Sol El:** Sağ elden bağımsız olarak çimdik basılı tutup sürükleyerek **Yukarı/Aşağı boyutlandırma** ve **Sağa/Sola 360° döndürme**.
3. **3B İzometrik Stüdyo & Akıllı Yerleşim:**
   * **Piksel-Hassasiyetli 3B Seçim & Z-Sıralama:** Masa önündeki/arkasındaki sandalyeler veya üst üste gelen eşyalar gerçek 3B yüzey derinliğine göre seçilir ve çizilir.
   * **Duvara Hizalama ve Duvara Asma:** Eşyalar duvar sınırları içinde kalır; duvara yaklaşınca hizalanır, duvar eşyaları arka duvarlara asılabilir.
   * **Masaüstü İstifleme & Çarpışma/Engel Kontrolü:** Masaüstü eşyalar masa/sehpa/TV ünitesi üzerine otomatik yükselir; zemin çarpışmaları ve kapı/pencere önü engelleri uyarıyla gösterilir.
4. **Kategorili Mobilya Çekmecesi, Palet ve Kayıt:**
   * **245 Türkçe 3B Mobilya:** 6 kategori, `<< Önceki` / `Sonraki >>` sayfalama ve kenara yaklaşarak kaydırma.
   * **Eşya Ayar Paleti:** Renk değiştirme, orijinal renge dönme, 45° döndürme, kopyalama, duvara asma/zemine indirme, kilitleme ve silme.
   * **Üst Araç Çubuğu:** `SİL`, `BOŞ ODA`, `GERİ AL`, `İLERİ AL`, `KAYDET`, `YÜKLE`, `FOTO`.

---

## 📁 Proje Yapısı

```text
InteriorAR/
├── assets/
│   ├── catalog_tr.json      # Türkçe mobilya isimleri ve çeviri sözlüğü
│   ├── models/              # 3D .obj/.mtl mobilya modelleri + MediaPipe hand_landmarker.task
│   └── 2d/                  # 2D izometrik önizleme ikonları
├── src/
│   ├── home_screen.py       # Açılış Ev Paketleri ana sayfası ve sayfalama
│   ├── house_packages.py    # Çoklu ev paketi klasör/meta yönetimi
│   ├── room_selector.py     # Paket içi 6 oda profili seçim ekranı
│   ├── room.py              # 6 oda profili, metrik kalibrasyon ve tuval önbelleği
│   ├── room_*.py            # 3B koordinat dönüşümü, izometrik çizim ve mimari sınırlar
│   ├── controller.py        # Sahne durumunu ve stüdyo bileşenlerini birleştiren kontrolcü
│   ├── pointer_filter.py    # Ortak sağ el imleç filtresi, ergonomik eşleme ve menü yardımcıları
│   ├── pointer_*.py         # Sağ el imleç girdisi, tıklama ve sahne etkileşimi
│   ├── left_hand_control.py # Sol elle mobilya boyutlandırma ve 360° döndürme
│   ├── studio_*.py          # Sahne eylemleri, kayıt/fotoğraf ve çizim sırası
│   ├── image_processing.py  # Düşük ışık CLAHE görüntü iyileştirme modülü
│   ├── cursor.py            # One-Euro Filter (1€) Hava Faresi imleci
│   ├── hand_tracker.py      # MediaPipe Tasks Vision (VIDEO modu) çift el takibi
│   ├── gesture.py           # Dwell-time (bekleme süresi) zamanlayıcısı
│   ├── furniture*.py        # Mobilya özellikleri, ölçüler, çarpışma ve tekil 3B çizim
│   ├── obj_model.py         # OBJ/MTL ayrıştırma ve model önbelleği
│   ├── scene_render.py      # Sahne katmanları, Z-sort çizim ve 3B piksel seçimi
│   ├── alignment.py         # Mobilya, duvar ve oda merkezi hizalaması
│   ├── physics.py           # Sol el dönüşümleri, çarpışma ve masaüstü yükseltme
│   ├── catalog.py           # 245 mobilya için Türkçe isimlendirme ve kategori motoru
│   ├── drawer*.py           # Kategorili mobilya çekmecesi ve kart çizimi
│   ├── templates.py         # Undo/Redo yığını, oda/paket bazlı JSON kayıt ve fotoğraf çıktısı
│   ├── text_renderer.py     # Önbellekli TrueType Türkçe Unicode metin motoru
│   ├── trash.py             # Sol alt çöp kutusu bırakma alanı
│   └── ui*.py               # Palet menüsü, üst araç çubuğu, hizalama çizgileri ve geri bildirim
├── tests/                   # Birim ve etkileşim testleri (unittest)
├── main.py                  # Ana kamera iş parçacığı ve ekran akış döngüsü
├── run.sh                   # Tek tıkla başlatma betiği
└── requirements.txt         # Gerekli kütüphaneler
```

---

## 🛠️ Kurulum ve Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

Otomatik testleri çalıştırmak için:

```bash
python3 -m unittest discover -s tests -v
```

---

## ✋ El Kontrolleri

* **Ana Sayfa & Oda Seçimi (Sağ El):** Paket/oda kartı veya `← GERİ` butonu üzerinde `1.8 sn` bekleyin ya da sabit çimdik yapın.
* **Sağ El (İşaret Parmağı):** Ekranda hava faresi imlecini hareket ettirir.
* **Sağ El (Çimdik):** Mobilyayı tutar/sürükler, bırakınca sabitler; üst butonları, çekmeceyi ve paleti tetikler.
* **Sağ El (Bekleme / Dwell):**
  * Sol alt `ODADAN ÇIK` butonunda `2.0 sn` bekleyerek oda otomatik kaydedilir ve paket odalarına dönülür.
  * Üst araç çubuğu butonları üzerinde `0.85 sn` bekleyerek işlem tetiklenir (`SİL`, `BOŞ ODA`, `GERİ AL`, `İLERİ AL`, `KAYDET`, `YÜKLE`, `FOTO`).
  * Bir eşya üzerinde `1.8 sn` bekleyerek Renk / 45° Döndür / +Kopyala / Duvara As / Kilitle / Sil paleti açılır.
  * Taşınan eşyayı sol alt çöp kutusuna götürüp bırakarak veya `0.85 sn` bekleyerek eşya silinir.
* **Sağ El (Düz El Yukarı/Aşağı):** Mobilya çekmecesini açar ve kapatır.
* **Sağ El (Çekmece Kaydırma):** Parmağınızı çekmecenin solundaki veya sağındaki kaydırma alanlarına götürdüğünüzde kartlar o yönde akıcı şekilde kayar.
* **Sol El (Çimdik Basılı Tut + Sürükle):** Yukarı/Aşağı hareketle mobilyayı büyütür/küçültür, Sağa/Sola hareketle 360° döndürür; çimdiği bırakınca sabitler.
* **Çıkış:** Pencereyi kapatın veya `Q` / `ESC` tuşuna basın (aktif oda çıkışta otomatik kaydedilir).
