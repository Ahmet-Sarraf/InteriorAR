# InteriorAR Studio 🛋️
### Yalnızca El Hareketleriyle Kontrol Edilen 3B İç Mekan Tasarım Stüdyosu

Bu proje, herhangi bir fiziksel fare veya klavye kısayolu kullanmadan, yalnızca **doğal el hareketleri ve web kamerası** ile 3B mobilyaları sanal stüdyo odasına yerleştirmeyi, boyutlandırmayı, döndürmeyi, özelleştirmeyi ve kaydetmeyi sağlayan bir bilgisayarlı görü uygulamasıdır.

---

## 🚀 Temel Özellikler

1. **Tamamen El Odaklı Çift El Kontrolü (Hava Faresi):**
   * **One-Euro Filter (1€ Filter):** El sabitken titreşimi sıfırlar, hızlı hareketlerde gecikmesiz takip sunar.
   * **Sağ El:** İmleç hareketi, çimdikle mobilya tutma/taşıma/bırakma, üst butonları ve çekmeceyi yönetme, eşya üzerinde bekleyerek palet menüsünü açma.
   * **Sol El:** Sağ elden bağımsız olarak çimdik basılı tutup sürükleyerek **Yukarı/Aşağı boyutlandırma** ve **Sağa/Sola 360° döndürme**.
2. **3B İzometrik Stüdyo & Akıllı Yerleşim:**
   * **Duvara Hizalama ve Duvara Asma:** Eşyalar duvar sınırları içinde kalır; duvara yaklaşınca hizalanır, duvar eşyaları arka duvarlara asılabilir.
   * **Masaüstü İstifleme & Çarpışma/Engel Kontrolü:** Masaüstü eşyalar masa/sehpa/TV ünitesi üzerine otomatik yükselir; zemin çarpışmaları ve kapı/pencere önü engelleri uyarıyla gösterilir.
3. **Kategorili Mobilya Çekmecesi, Palet ve Kayıt:**
   * **122 Türkçe 3B Mobilya:** 6 kategori, `<< Önceki` / `Sonraki >>` sayfalama ve kenara yaklaşarak kaydırma.
   * **Eşya Ayar Paleti:** Renk değiştirme, orijinal renge dönme, 45° döndürme, kopyalama, duvara asma/zemine indirme, kilitleme ve silme.
   * **Temel Üst Araç Çubuğu:** `SİL`, `BOŞ ODA`, `GERİ AL`, `İLERİ AL`, `KAYDET`, `YÜKLE`, `FOTO`.

---

## 📁 Proje Yapısı

```
InteriorAR/
├── assets/
│   ├── catalog_tr.json    # Türkçe mobilya isimleri ve çeviri sözlüğü
│   ├── models/            # 3D .obj ve .mtl mobilya modelleri + MediaPipe hand_landmarker.task
│   └── 2d/                # 2D izometrik önizleme ikonları
├── src/
│   ├── text_renderer.py   # Önbellekli TrueType Türkçe Unicode metin motoru
│   ├── room.py            # 3B stüdyo oda ayarları ve tuval önbelleği
│   ├── room_*.py          # 3B koordinat dönüşümü, izometrik çizim ve mimari sınırlar
│   ├── controller.py      # Sahne durumunu ve stüdyo bileşenlerini birleştiren kontrolcü
│   ├── pointer_*.py       # Sağ el imleç girdisi, tıklama ve sahne etkileşimi
│   ├── left_hand_control.py # Sol elle mobilya boyutlandırma ve döndürme
│   ├── studio_*.py        # Sahne eylemleri, kayıt/fotoğraf ve çizim sırası
│   ├── cursor.py          # One-Euro Filter (1€) Hava Faresi imleci
│   ├── hand_tracker.py    # MediaPipe Tasks Vision (VIDEO modu) çift el takibi
│   ├── gesture.py         # Dwell-time (bekleme süresi) zamanlayıcısı
│   ├── furniture*.py      # Mobilya özellikleri, ölçüler, çarpışma ve tekil 3B çizim
│   ├── obj_model.py       # OBJ/MTL ayrıştırma ve model önbelleği
│   ├── scene_render.py    # Sahne katmanları ve 3B yüzey derinlik sıralaması
│   ├── alignment.py       # Mobilya, duvar ve oda merkezi hizalaması
│   ├── physics.py         # Sol el dönüşümleri, çarpışma ve masaüstü yükseltme
│   ├── catalog.py         # 122 mobilya için Türkçe isimlendirme ve kategori motoru
│   ├── drawer*.py         # Kategorili mobilya çekmecesi ve kart çizimi
│   ├── templates.py       # Undo/Redo yığını, tek dosyalı JSON kaydet/yükle ve fotoğraf çıktısı
│   ├── trash.py           # Sol alt çöp kutusu bırakma alanı
│   └── ui*.py             # Palet menüsü, üst araç çubuğu, hizalama çizgileri ve geri bildirim
├── main.py                # Ana kamera ve el takibi uygulama döngüsü
├── run.sh                 # Tek tıkla başlatma betiği
└── requirements.txt       # Gerekli kütüphaneler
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

* **Sağ El (İşaret Parmağı):** Ekranda hava faresi imlecini hareket ettirir.
* **Sağ El (Çimdik):** Mobilyayı tutar/sürükler, ikinci çimdikle bırakır; üst butonları, çekmeceyi ve paleti tetikler.
* **Sağ El (Bekleme / Dwell):**
  * Üst araç çubuğu butonları üzerinde `0.85 sn` bekleyerek işlem tetiklenir (`SİL`, `BOŞ ODA`, `GERİ AL`, `İLERİ AL`, `KAYDET`, `YÜKLE`, `FOTO`).
  * Bir eşya üzerinde `1.8 sn` bekleyerek Renk / 45° Döndür / +Kopyala / Duvara As / Kilitle / Sil paleti açılır.
  * Taşınan eşyayı sol alt çöp kutusuna götürüp bırakarak veya `0.85 sn` bekleyerek eşya silinir.
* **Sağ El (Düz El Yukarı/Aşağı):** Mobilya çekmecesini açar ve kapatır.
* **Sağ El (Çekmece Kaydırma):** Parmağınızı çekmecenin solundaki veya sağındaki boş kaydırma alanlarına götürdüğünüzde kartlar o yönde akıcı şekilde kayar.
* **Sol El (Çimdik Basılı Tut + Sürükle):** Yukarı/Aşağı hareketle mobilyayı büyütür/küçültür, Sağa/Sola hareketle 360° döndürür; çimdiği bırakınca sabitler.
* **Çıkış:** Pencereyi kapatın veya `Q` / `ESC` tuşuna basın.
