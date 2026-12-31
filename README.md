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
   * **245 Türkçe 3B Mobilya:** 5 ana kategori (+ `TÜMÜ`), `<< Önceki` / `Sonraki >>` sayfalama ve kenara yaklaşarak akıcı kaydırma.
   * **Eşya Ayar Paleti:** Renk değiştirme, orijinal renge dönme, 45° döndürme, kopyalama, duvara asma/zemine indirme, kilitleme ve silme.
   * **Üst Araç Çubuğu:** `SİL`, `KOPYALA`, `BOŞ ODA`, `GERİ AL`, `İLERİ AL`, `KAYDET`, `YÜKLE`, `FOTO`.
5. **Güvenlik ve Hızlı Jest Kısayolları:**
   * **Yumruk Kilidi (2 sn):** Kapalı yumruk 2 saniye tutulduğunda tüm el hareketleri kilitlenir/açılır; kayıtlı odalar yanlış müdahaleyi önlemek için kilitli açılır.
   * **Hızlı Klonlama (V İşareti / `KOPYALA`):** İki parmak (V) 0.8 sn tutulduğunda veya `KOPYALA` butonuna basıldığında seçili eşya mevcut boyutu, yönü ve rengiyle klonlanır.
   * **El Sallayarak Çıkış:** Açık elle 2–3 kez yanlara el sallandığında 3 saniyelik geri sayım başlar ve aktif oda otomatik kaydedilerek uygulama kapanır.

---

## 📦 Veri Seti ve 3B Mobilya Kataloğu

Uygulamada kullanılan veri seti; gerçek zamanlı CPU tabanlı 3B çizime (OpenCV + NumPy) uygun **low-poly 3B mobilya modelleri**, bunlara karşılık gelen **2B izometrik önizleme görselleri**, **Türkçe katalog sözlüğü** ve **el takibi yapay zeka modeli** olmak üzere dört ana bileşenden oluşur.

### 1. Genel Veri Seti Özeti

| Bileşen | Konum | Miktar | Özellikler |
| :--- | :--- | :---: | :--- |
| **3B Ham Model Dosyaları** | `assets/models/*.obj`, `*.mtl` | 265 `.obj` + 265 `.mtl` | Wavefront OBJ geometri + MTL diffuse (`Kd`) materyal tanımları |
| **Aktif Mobilya Kataloğu** | `src/catalog.py` üzerinden taranır | **245 çeşit mobilya** | 20 adet yapısal parça (duvar, kapı boşluğu, zemin, merdiven) filtrelenir |
| **2B Önizleme İkonları** | `assets/2d/*.png` | 685 PNG (**245/245 kapsama**) | Şeffaf arka planlı (RGBA) izometrik önizlemeler (`_SE.png` öncelikli) |
| **Türkçe İsim Sözlüğü** | `assets/catalog_tr.json` | 245 tam eşleme + 89 kelime | Tüm katalog öğeleri için Türkçe adlar ve yeni modeller için otomatik çeviri |
| **El Takibi Modeli** | `assets/models/hand_landmarker.task` | 1 model (~7.5 MB) | Google MediaPipe Tasks Vision 21 eklem noktalı çift el algılama modeli |
| **Kayıtlı Sahne Verileri** | `designs/` & `designs/packages/` | JSON tasarımlar | Oda profili, konum, ölçek, açı, renk, duvar ve kilit durumlarını saklar |

> **Veri Kaynağı ve Birleşim:** 245 aktif mobilya; temel izometrik mobilya koleksiyonu ([Kenney Furniture Kit](https://kenney.nl/assets/furniture-kit), 122 model), genişletilmiş iç mekan seti (`uhi*`, 100 model) ve modern dekorasyon/oturma setinin (`fp*`, 23 model) ortak ölçek ve Türkçe kategori şeması altında birleştirilmesiyle oluşturulmuştur.

### 2. Kategori Bazlı Mobilya Çeşitliliği (245 Çeşit)

| Kategori | Çeşit Sayısı | Oran | Örnek Mobilyalar |
| :--- | :---: | :---: | :--- |
| **Aydınlatma & Dekor** | 81 | %33,1 | Avizeler, masa/zemin/duvar lambaları, tavan vantilatörü, TV, laptop, monitör, halılar, bitkiler, tablolar, saatler |
| **Mutfak & Banyo** | 63 | %25,7 | Mutfak tezgahları, alt/üst dolaplar, fırın, buzdolabı, davlumbaz, kahve makinesi, lavabo, küvet, duş, çamaşır makinesi |
| **Yatak & Dolap** | 42 | %17,1 | Tek/çift kişilik/king yataklar, ranza, gardırop, şifonyer, komodin, açık/kapalı kitaplıklar, TV üniteleri, vestiyer |
| **Koltuk & Oturma** | 40 | %16,3 | Üçlü/köşe kanepeler, modern berjerler, çalışma koltukları, yemek sandalyeleri, minderli banklar, tabureler, puflar |
| **Masa & Çalışma** | 19 | %7,8 | Çalışma masaları, köşe çalışma masaları, yemek masaları, orta/yan sehpalar, çift katlı sehpalar |
| **TOPLAM (`TÜMÜ`)** | **245** | **%100** | **Tüm kategoriler tek çekmecede filtrelenebilir** |

### 3. Fiziksel Yerleşim ve Çizim Katmanı Özellikleri

Her mobilya, dosya kimliğine göre otomatik olarak bir çizim katmanına ve fiziksel davranış sınıfına atanır (`src/furniture.py`):

| Yerleşim Sınıfı / Katman | Çeşit Sayısı | Sahne ve Fizik Davranışı |
| :--- | :---: | :--- |
| **Zemin / Halı (Katman 0)** | 8 | Tüm mobilyaların altında çizilir; diğer eşyalarla çarpışma uyarısı üretmez. |
| **Zemin Mobilyaları (Katman 1)** | 170 | Zemin çarpışma kontrolüne ve kapı/pencere önü engel denetimine tabidir. Bu gruptaki **90 çeşit mobilya** (masa, sehpa, TV ünitesi, tezgah, yatak, kanepe, komodin vb.) **destek yüzeyi sağlayıcı** olarak işlev görür. |
| **Masaüstü Öğeleri (Katman 2)** | 36 | Laptop, TV, kitap, masa lambası, kahve makinesi vb. destek yüzeyi üzerine bırakıldığında otomatik olarak yüzey yüksekliğine yükselir ve masa taşındığında birlikte hareket eder. |
| **Duvar Montajlı Öğeler (Katman 2)** | 16 | Ayna, tablo, duvar saati, duvar aplikleri, perde, davlumbaz vb. arka duvarlara otomatik hizalanıp dikey yükseklikte kaydırılabilir. (TV, monitör ve hoparlör gibi öğeler de duvara itildiğinde otomatik duvar moduna geçer.) |
| **Tavan Montajlı Öğeler (Katman 3)** | 15 | Avizeler, tavan lambaları ve tavan vantilatörleri sabit yükseklikte en üst katmanda çizilir. |

### 4. Geometri, Materyal ve Ölçekleme Karakteristikleri

* **Low-Poly Optimizasyonu:** Harici GPU/OpenGL motoru gerektirmeden yüksek FPS sağlamak için hafif ağ yapısı kullanılır.
  * **Köşe (Vertex) Sayısı:** Model başına **16 – 1.982** arası (ortalama **164 köşe**, katalog toplamı **40.231 köşe**).
  * **Yüzey (Face/Poligon) Sayısı:** Model başına **24 – 1.752** arası (ortalama **285 yüzey**, katalog toplamı **69.709 yüzey**).
* **Çoklu Materyal & Dinamik Renklendirme:** Her model **1 – 7** arası (ortalama **2,4**) `.mtl` diffuse materyali içerir. Ahşap ve kumaş gibi ana yüzeyler ayar paletiyle canlı olarak boyanabilirken, `metal` ve `glass` materyalleri orijinal dokusunu koruyup Blinn-Phong parlaklık (specular) efekti alır.
* **Normalizasyon ve Gerçekçi Ölçeklendirme:** Yüklenen her `.obj` modeli merkezlenip en büyük ekseni `1.0` birim olacak şekilde normalize edilir; ardından eşya türüne göre göreceli varsayılan piksel ölçeği (`34 px` küçük aksesuarlar – `210 px` büyük halılar) ve aktif odanın metre kalibrasyonu uygulanır.
* **Taban İzi (Convex Hull):** Her modelin zemin düzlemindeki (`XZ`) gerçek dışbükey zarfı yükleme aşamasında hesaplanır; çarpışma tespiti ve masa-sandalye / yatak-komodin / kanepe-puf gibi doğal ikili istisnaları bu geometri üzerinden yönetilir.

---

## 📁 Proje Yapısı

```text
InteriorAR/
├── assets/
│   ├── catalog_tr.json      # 245 mobilya için Türkçe adlar ve 89 terimlik çeviri sözlüğü
│   ├── models/              # 265 adet 3D .obj/.mtl modeli + MediaPipe hand_landmarker.task
│   └── 2d/                  # 685 adet 2D izometrik önizleme ikonu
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
│   ├── hand_tracker.py      # MediaPipe Tasks Vision (VIDEO modu) çift el takibi ve jestler
│   ├── gesture.py           # Dwell-time, yumruk kilidi ve el sallama zamanlayıcıları
│   ├── furniture*.py        # Mobilya özellikleri, ölçüler, çarpışma ve tekil 3B çizim
│   ├── obj_model.py         # OBJ/MTL ayrıştırma ve model önbelleği
│   ├── scene_render.py      # Sahne katmanları, Z-sort çizim ve 3B piksel seçimi
│   ├── alignment.py         # Mobilya, duvar ve oda merkezi hizalaması
│   ├── physics.py           # Sol el dönüşümleri, çarpışma ve masaüstü yükseltme
│   ├── catalog.py           # 245 mobilya için Türkçe isimlendirme ve kategori motoru
│   ├── drawer*.py           # Kategorili mobilya çekmecesi ve kart çizimi
│   ├── templates.py         # Undo/Redo yığını, oda/paket bazlı JSON kayıt ve fotoğraf çıktısı
│   ├── text_renderer.py     # Önbellekli TrueType Türkçe Unicode metin motoru
│   ├── macos_window.py      # macOS Cocoa koyu tam ekran pencere senkronizasyonu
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
  * Üst araç çubuğu butonları üzerinde `0.85 sn` bekleyerek işlem tetiklenir (`SİL`, `KOPYALA`, `BOŞ ODA`, `GERİ AL`, `İLERİ AL`, `KAYDET`, `YÜKLE`, `FOTO`).
  * Bir eşya üzerinde `1.8 sn` bekleyerek Renk / 45° Döndür / +Kopyala / Duvara As / Kilitle / Sil paleti açılır.
  * Taşınan eşyayı sol alt çöp kutusuna götürüp bırakarak veya `0.85 sn` bekleyerek eşya silinir.
* **Sağ El (Düz El Yukarı/Aşağı):** Mobilya çekmecesini açar ve kapatır.
* **Sağ El (Çekmece Kaydırma):** Parmağınızı çekmecenin solundaki veya sağındaki kaydırma alanlarına götürdüğünüzde kartlar o yönde akıcı şekilde kayar.
* **Sol El (Çimdik Basılı Tut + Sürükle):** Yukarı/Aşağı hareketle mobilyayı büyütür/küçültür, Sağa/Sola hareketle 360° döndürür; çimdiği bırakınca sabitler.
* **Hızlı Klonlama (V İşareti):** İşaret ve orta parmağı açık (V işareti) `0.8 sn` tutarak hedef mobilyayı mevcut boyutu, yönü ve rengiyle klonlayıp ele alırsınız.
* **Yumruk Kilidi (`2.0 sn`):** Kapalı yumruk tutarak el kontrolünü kilitleyebilir veya kilidi açabilirsiniz.
* **Tam Ekran & Çıkış:** Açık elle 2–3 kez yanlara el sallayarak (3 sn geri sayımlı oto-kayıt), pencereyi kapatarak veya `Q` / `ESC` tuşlarıyla çıkabilirsiniz; `F` tuşu tam ekranı açar/kapatır.
