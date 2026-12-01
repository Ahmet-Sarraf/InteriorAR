# InteriorAR Studio 🛋️
### Temassız Mekansal Artırılmış Gerçeklik & Hava Faresi İç Mimari Asistanı
*(Touchless Spatial AR & Air Mouse Interior Design Assistant)*

Bu proje, iç mimarların ve tasarımcıların boş mekanlarda herhangi bir fiziksel fare veya klavye kullanmadan, yalnızca **doğal el hareketleri ve web kamerası** ile 3D mobilyaları dijital stüdyo tuvaline veya gerçek odaya yerleştirmesini, boyutlandırmasını ve özelleştirmesini sağlayan bir bilgisayarlı görü ve artırılmış gerçeklik (AR) sistemidir.

---

## 🚀 Öne Çıkan Özellikler

1. **Mimari Sanal Mekan Editörü & Çift Yönlü 3B ↔ 2B Koordinat Haritalama:**
   * **Gerçekçi Zemin Malzemeleri (`O`):** Açık Meşe Parke, Koyu Ceviz Parke, İtalyan Mermeri, Modern Mimari Beton ve Minimal CAD Izgara seçenekleri.
   * **3B İzometrik Duvarlar & Renkler (`U`):** Sıcak Fildişi, Adaçayı Yeşili, İskandinav Gri ve Derin Gece Mavisi boya seçenekleri, köşe birleşimleri ve süpürgelik detayları.
   * **Oda Boyutları (`B`):** Standart Salon (6.5m x 5.5m), Geniş Açık Plan (8.0m x 6.5m) ve Kompakt Oda (5.0m x 4.2m).
   * **Birebir 3B ↔ 2B Kat Planı Dönüşümü (`P`):** 3B İzometrik Stüdyo ile 2B CAD Kat Planı arasında geçiş yapıldığında tüm mobilyaların odadaki gerçek fiziksel koordinatları $(u, v)$ korunur.
   * **Gerçek 3B Zemin Sınırları & Duvara Otomatik Hizalama:** Mobilyalar 3B duvarların içinden geçemez; duvara yaklaştırılan koltuk, yatak, dolap ve masalar duvara mıknatıslı yapışır ve otomatik olarak duvara paralel döner.
2. **Çok Katmanlı Yükseklik (Masaüstü Eşyalar) & Çarpışma Kontrolü:**
   * **Masaüstü / Üst Yüzey İstifleme:** Dizüstü bilgisayar, monitör, TV, abajur, kitap veya küçük bitkiler bir masa, sehpa, TV ünitesi veya komodin üzerine bırakıldığında otomatik olarak yüzey yüksekliğine (`elevation_px`) çıkar.
   * **Gerçek Taban İzi (Convex Hull) & Çarpışma Uyarısı:** Her 3B model kendi gerçek taban izdüşümünü (dışbükey zarf) hesaplar. İki zemin mobilyası üst üste bindiğinde **`ÇARPIŞMA UYARISI!`** verir.
3. **One-Euro Filter (1€ Filter) Hava Faresi & Tam Türkçe Arayüz:**
   * **Hıza Duyarlı Adaptif İmleç:** El sabitken titremeyi tamamen sıfırlar, el hızlı hareket ederken gecikmesiz (zero-lag) takip eder.
   * **TrueType Türkçe Font Motoru:** Tüm arayüzde önbellekli, yüksek çözünürlüklü Türkçe karakter desteği (`Ç, Ğ, İ, Ö, Ş, Ü, °, m²`).
   * **Sayfalı Mobilya Çekmecesi:** Yapısal duvar/zemin bloklarından arındırılmış 120 gerçek mobilya, 6 kategori ve `<< Önceki` / `Sonraki >>` hızlı sayfalama butonları.

---

## 📁 Proje Yapısı

```
InteriorAR/
├── assets/
│   ├── models/            # 3D .obj ve .mtl mobilya modelleri + MediaPipe hand_landmarker.task
│   └── 2d/                # 2D izometrik önizleme ikonları
├── src/
│   ├── text_renderer.py   # Önbellekli TrueType Türkçe Unicode metin motoru
│   ├── room.py            # Oda ayarları, kayıt biçimi ve tuval önbelleği
│   ├── room_*.py           # Koordinat dönüşümü, oda çizimi, mimari sınırlar ve AR kalibrasyonu
│   ├── controller.py      # Sahne durumunu ve stüdyo bileşenlerini birleştiren kontrolcü
│   ├── pointer_*.py        # El/fare girdisi, tıklama ve sahne etkileşimi
│   ├── left_hand_control.py # Sol elle mobilya boyutlandırma ve döndürme
│   ├── studio_*.py         # Görünüm, kayıt, sahne eylemleri, klavye ve çizim sırası
│   ├── cursor.py          # One-Euro Filter (1€) Air Mouse ve dinamik şekil değiştiren imleç
│   ├── hand_tracker.py    # MediaPipe Tasks Vision (VIDEO modu) çift el takibi
│   ├── gesture.py         # Dwell-time (bekleme süresi) ve uzamsal etkileşim matematiği
│   ├── furniture.py       # Mobilya özellikleri, ölçüler, kayıt ve çarpışma
│   ├── obj_model.py       # OBJ/MTL ayrıştırma ve model önbelleği
│   ├── furniture_render.py # Tekil mobilya çizimi ve taban izdüşümü
│   ├── scene_render.py    # Sahne katmanları ve yüzey derinlik sıralaması
│   ├── alignment.py       # Mobilya, duvar ve oda merkezi hizalaması
│   ├── catalog.py         # 120 mobilya için Türkçe isimlendirme ve kategori motoru
│   ├── drawer.py          # Katalog filtresi, kaydırma ve seçim durumu
│   ├── drawer_render.py   # Mobilya çekmecesi ve kart çizimi
│   ├── templates.py       # Hazır oda şablonları, Undo/Redo yığını ve çoklu JSON kayıt sistemi
│   ├── ui.py              # Mobilya renk ve işlem paleti
│   └── ui_*.py             # Araç çubuğu, hizalama çizgileri ve ekran üstü geri bildirim
├── main.py                # Ana Hava Faresi ve AR uygulama döngüsü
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

Web kamerası olmayan ortamlarda veya doğrudan fare ile kullanmak için:

```bash
python3 main.py --no-camera
```

Otomatik testleri çalıştırmak için:

```bash
python3 -m unittest discover -s tests -v
```

---

## 🕹️ Kontroller ve Kısayollar

* **Fare Kontrolü (Kamerasız veya El Algılanmadığında Otomatik Aktif):**
  * `SOL TIK (Sürükle veya Tıkla)`: Mobilyayı tutar/taşır, üst araç çubuğu ve çekmece butonlarını tetikler
  * `SAĞ TIK`: Mobilya üzerinde Renk / 45° Döndürme / Duvara As / +Kopyala menüsünü açar
  * `FARE TEKERLEĞİ`: Seçili veya tutulan mobilyayı büyütür/küçültür; çekmece açıkken kartları kaydırır
* **Hava Faresi (Sağ El & Sol El Görev Ayrımı):**
  * `SAĞ EL (İşaret Parmağı)`: Ekranda ana fare imlecini hareket ettirir
  * `SAĞ EL (1. Çimdik)`: Mobilyayı tutar ve sürükler (duvarlarla ve diğer eşyalarla akıllı hizalanır)
  * `SAĞ EL (2. Çimdik)`: Mobilyayı yerine bırakır ve sabitler
  * `SOL EL (Çimdik Basılı Tut -> Sürükle -> Bırak)`: Sağ elden bağımsız olarak; **Yukarı/Aşağı** hareketle mobilyayı **büyütür/küçültür**, **Sağa/Sola** hareketle **360° döndürür**, çimdiği bırakınca anında sabitler (kademeli çekmeye uygundur)
  * `Üst Araç Çubuğu`: Sağ el imleciyle `0.85 sn` bekleyerek veya çimdikleyerek tüm oda, görünüm, şablon, geri/ileri al ve kayıt araçlarını tetikler
  * `1.8 sn Eşya Üzerinde Bekle`: Renk, 45° Döndürme ve **+Kopyala** Menüsünü açar
* **Klavye Kısayolları:**
  * `A`: **Canlı AR Kamera Modu** (`[` ve `]` tuşları ile gerçek zemin eğimi kalibrasyonu)
  * `P`: **3B İzometrik Stüdyo <-> 2B Kuşbakışı Kat Planı** görünümü arasında geçiş (konumları korur)
  * `O` / `U` / `B`: **Zemin Malzemesi (`O`)**, **Duvar Rengi (`U`)** ve **Oda Boyutu (`B`)** değiştir
  * `1` / `2` / `3` / `0`: Hazır Şablon yükle (`1: Modern Salon`, `2: Çalışma Odası`, `3: Yatak Odası`, `0: Boş Oda`)
  * `Z` / `Y`: Son işlemi **Geri Al - Undo (`Z`)** / **İleri Al - Redo (`Y`)**
  * `S` / `L` / `TAB`: Tasarımı **Kaydet (`S`)** / **Yükle (`L`)** / Kayıt Yuvası Değiştir (`TAB`: Slot 1-3)
  * `F`: Arayüzsüz **Temiz Fotoğraf Çıktısı (Snapshot)** al (`snapshots/` klasörüne kaydeder)
  * `M`: Sahnedeki **Malzeme & Eşya Listesini (CSV)** dışa aktar (`exports/` klasörüne kaydeder)
  * `/`: Mobilya çekmecesinde **Canlı Arama** modunu aç
  * `K`: Seçili veya tutulan mobilyayı **kopyala / çoğalt**
  * `D` / `,` / `.`: Mobilya çekmecesini aç-kapat (`D`) / Önceki-Sonraki sayfa (`,` ve `.`)
  * `V`: Sağ üstteki küçük kamera monitörünü aç / kapat
  * `E`: Düşük ışık için **CLAHE Histogram Eşitleme** modunu değiştir (`Otomatik / Açık / Kapalı`)
  * `T`: Canlı AR modunda **Canny + Hough Çizgi Algılama** katmanını aç / kapat
  * `R` / `+` / `-` / `C`: 45° döndür (`R`) / Büyüt-Küçült (`+`/`-`) / Renk değiştir (`C`)
  * `H`: Seçili/tutulan eşyayı **Duvara As / Zemine İndir** (`is_wall_item` geçişi)
  * `SPACE`: Tutulan mobilyayı bırak / sabitle
  * `Q` veya `ESC`: Çıkış
