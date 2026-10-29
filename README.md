# InteriorAR Studio 🛋️
### Temassız Mekansal Artırılmış Gerçeklik & Hava Faresi İç Mimari Asistanı
*(Touchless Spatial AR & Air Mouse Interior Design Assistant)*

Bu proje, iç mimarların ve tasarımcıların boş mekanlarda herhangi bir fiziksel fare veya klavye kullanmadan, yalnızca **doğal el hareketleri ve web kamerası** ile 3D mobilyaları dijital studio tuvaline veya gerçek odaya yerleştirmesini, boyutlandırmasını ve özelleştirmesini sağlayan bir bilgisayarlı görü ve artırılmış gerçeklik (AR) sistemidir.

---

## 🚀 Yeni Özellikler: Air Mouse (Hava Faresi) Sistemi

1. **Mimari Sanal Mekan Editörü (Virtual Room Builder):**
   * **Gerçekçi Zemin Malzemeleri (`O`):** Açık Meşe Parke, Koyu Ceviz Parke, İtalyan Mermeri, Modern Mimari Beton ve Minimal CAD Izgara seçenekleri.
   * **3B İzometrik Duvarlar & Renkler (`U`):** Sıcak Fildişi, Adaçayı Yeşili, İskandinav Gri ve Derin Gece Mavisi boya seçenekleri, köşe birleşimleri ve süpürgelik detayları.
   * **Oda Boyutları (`B`):** Standart Salon (5.5m x 4.2m), Geniş Mekan (7.0m x 5.0m) ve Kompakt Oda (4.0m x 3.2m).
   * **2B CAD Kat Planı & Mimari Açıklıklar:** Üst duvar pencereleri (1.4m), mimari açılış yaylı giriş kapısı (90cm), metrik duvar ölçüleri ve alan hesabı ($m^2$).
   * Sağ üst köşede elinizi görebilmeniz için küçük bir canlı kamera monitörü (PIP) yer alır *(İstenirse `V` tuşuyla gizlenebilir)*.
2. **Dinamik Şekil Değiştiren Mouse İmleci (Air Cursor):**
   * **Serbest Gezinme:** Beyaz-camgöbeği şık fare ok imleci işaret parmağınızı yumuşakça (titremeleri filtreleyerek) takip eder.
   * **Yaklaşma (Hover):** Mobilyanın üzerine geldiğinizde imleç genişler.
   * **Seçim & Bekleme (Dwell-Time):** Bir nesnenin veya butonun üzerinde durduğunuzda, **imlecin tam etrafında dönen yeşil bir yükleme çemberi** oluşur.
   * **Tutma (Holding):** Mobilyayı tuttuğunuzda imleç kilitli bir tutma pençesine dönüşür ve yanında `TUTULUYOR: [Mobilya]` rozeti çıkar.
3. **Ergonomik "Tek Tıkla Tut & Bırak" (Sticky Pick & Place):**
   * Mobilyanın üzerindeyken bir kez çimdik yapın ➔ Mobilya imlece tutunur.
   * **Parmaklarınızı sürekli sıkı tutmak zorunda kalmazsınız!** Elinizi tamamen açabilir, parmaklarınızı serbest bırakabilirsiniz.
   * İstediğiniz yere gelince bir kez daha çimdik yapın ➔ Mobilya odaya sabitlenir.
4. **Altta Durum Bildirim Paneli:**
   * Ekranın altında `[📦 TUTULUYOR]` ve `[✅ YERLEŞTİRİLDİ]` gibi Türkçe durum bildirimleri çıkar.

---

## 📁 Proje Yapısı

```
InteriorAR/
├── assets/
│   ├── models/            # 140+ adet 3D .obj ve .mtl dosyaları (Koltuk, Lamba, Masa, Bitki vb.)
│   └── 2d/                # 560 adet 2D izometrik önizleme ve görsel varlıklar
├── src/
│   ├── room.py            # Sanal oda editörü: Zemin malzemeleri, 3B duvarlar ve 2B CAD planı
│   ├── cursor.py          # Titreme filtreli Air Mouse ve dinamik şekil değiştiren imleç
│   ├── hand_tracker.py    # MediaPipe Tasks Vision (Apple Silicon Metal hızlandırmalı) el takibi
│   ├── gesture.py         # Dwell-time (bekleme süresi) ve çimdikleme matematiği
│   ├── furniture.py       # 3D OBJ model yükleyici, perspektif projeksiyon ve aydınlatma
│   ├── templates.py       # Hazır oda şablonları, geri alma (undo) ve JSON kayıt sistemi
│   └── ui.py              # Cam HUD, üst araç çubuğu, radyal yükleme barı ve renk paleti
├── main.py                # Ana Hava Faresi ve AR uygulama döngüsü
├── run.sh                 # Tek tıkla başlatma betiği
└── requirements.txt       # Gerekli kütüphaneler
```

---

## 🕹️ Kontroller ve Kısayollar

* **Hava Faresi (Sağ El & Sol El Görev Ayrımı):**
  * `SAĞ EL (İşaret Parmağı)`: Ekranda ana fare imlecini hareket ettirir
  * `SAĞ EL (1. Çimdik)`: Mobilyayı tutar ve sürükler (diğer eşyalarla akıllı hizalanır)
  * `SAĞ EL (2. Çimdik)`: Mobilyayı yerine bırakır ve sabitler
  * `SOL EL (Çimdik + Hareket)`: Sağ elden tamamen bağımsız olarak; **Yukarı/Aşağı** hareketle mobilyayı **büyütür/küçültür**, **Sağa/Sola** hareketle **360° döndürür** (İmleci çalmaz, kazara bırakmaya veya sıçramaya yol açmaz!)
  * `Üst Araç Çubuğu`: Sağ el imleciyle `0.85 sn` bekleyerek veya çimdikleyerek **3B/2B Plan**, **Canlı AR (`A`)**, **Hazır Oda Şablonları (`1: Salon`, `2: Ofis`, `3: Yatak`, `0: Boş Oda`)**, **Geri Al (`Z`)**, **Kaydet (`S`)**, **Yükle (`L`)** ve **Fotoğraf (`F`)** butonlarını tetikler
  * `1.8 sn Üzerinde Bekle`: Renk, Döndürme ve **+Kopyala** Menüsünü açar
  * `0.8 sn Butonda Bekle`: Rengi seçer, 45° döndürür veya eşyayı çoğaltır (`+KOPYA`)
* **Klavye Kısayolları:**
  * `A`: **Canlı AR Kamera Modu** (Gerçek oda görüntüsü üzerine 3B perspektif ızgara ve mobilya yerleştirme)
  * `O`: **Sanal Zemin Malzemesini Değiştir** (Açık Meşe, Koyu Ceviz, İtalyan Mermeri, Modern Beton, CAD Izgara)
  * `U`: **Sanal Duvar Rengini Değiştir** (Sıcak Fildişi, Adaçayı Yeşili, İskandinav Gri, Derin Gece Mavisi)
  * `B`: **Sanal Oda Boyutunu Değiştir** (Standart Salon, Geniş Mekan, Kompakt; mevcut mobilyaları odaya göre otomatik ölçekler)
  * `1` / `2` / `3`: Hazır Oda Şablonu yükle (`1: Modern Salon`, `2: Çalışma Odası`, `3: Yatak Odası`)
  * `0`: Boş Oda (Sahnedeki tüm eşyaları temizler)
  * `P`: **3B İzometrik Stüdyo <-> 2B Kuşbakışı Kat Planı** görünümü arasında yumuşak geçiş yap
  * `Z`: Son işlemi **Geri Al (Undo)**
  * `S` / `L`: Tasarımı ve oda ayarlarını `designs/kayitli_oda.json` dosyasına **Kaydet (`S`)** / **Yükle (`L`)**
  * `F`: Arayüzsüz **Temiz Fotoğraf Çıktısı (Snapshot)** al (`snapshots/` klasörüne kaydeder)
  * `K`: Seçili veya tutulan mobilyayı **kopyala / çoğalt**
  * `D`: Mobilya çekmecesini aç / kapat
  * `V`: Sağ üstteki küçük kamera monitörünü aç / kapat
  * `R`: 45° manuel döndür
  * `+` / `-`: Büyüt / Küçült
  * `C`: Renkleri sırayla değiştir
  * `SPACE`: Tutulan mobilyayı bırak / sabitle
  * `Q` veya `ESC`: Çıkış
