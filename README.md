# InteriorAR Studio 🛋️
### Temassız Mekansal Artırılmış Gerçeklik & Hava Faresi İç Mimari Asistanı
*(Touchless Spatial AR & Air Mouse Interior Design Assistant)*

Bu proje, iç mimarların ve tasarımcıların boş mekanlarda herhangi bir fiziksel fare veya klavye kullanmadan, yalnızca **doğal el hareketleri ve web kamerası** ile 3D mobilyaları dijital studio tuvaline veya gerçek odaya yerleştirmesini, boyutlandırmasını ve özelleştirmesini sağlayan bir bilgisayarlı görü ve artırılmış gerçeklik (AR) sistemidir.

---

## 🚀 Yeni Özellikler: Air Mouse (Hava Faresi) Sistemi

1. **Temiz Studio Tuvali (CAD / 3D Grid Arka Planı):**
   * Kamera görüntüsü yerine şık bir mimari stüdyo tuvali ve perspektif zemin ızgarası açılır. *(İstenirse `B` tuşuyla canlı kamera görüntüsüne geçilebilir).*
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
│   ├── cursor.py          # Titreme filtreli Air Mouse ve dinamik şekil değiştiren imleç
│   ├── hand_tracker.py    # MediaPipe Tasks Vision (Apple Silicon Metal hızlandırmalı) el takibi
│   ├── gesture.py         # Dwell-time (bekleme süresi) ve çimdikleme matematiği
│   ├── furniture.py       # 3D OBJ model yükleyici, perspektif projeksiyon ve aydınlatma
│   └── ui.py              # Studio tuvali, cam HUD, radyal yükleme barı ve renk paleti
├── main.py                # Ana Hava Faresi ve AR uygulama döngüsü
├── run.sh                 # Tek tıkla başlatma betiği
└── requirements.txt       # Gerekli kütüphaneler
```

---

## 🕹️ Kontroller ve Kısayollar

* **Hava Faresi (El Hareketleri):**
  * `İşaret Parmağı`: Ekranda fare imlecini hareket ettirir
  * `1. Çimdik`: Mobilyayı tutar (el serbestçe taşınabilir)
  * `2. Çimdik`: Mobilyayı yerine bırakır ve sabitler
  * `1.8 sn Üzerinde Bekle`: Renk & Döndürme Menüsünü açar (imleç etrafında çember döner)
  * `0.8 sn Butonda Bekle`: Rengi seçer veya 45° döndürür
  * `İki El Çimdik`: İki el arasındaki mesafeyle mobilyayı büyütür / küçültür
* **Klavye Kısayolları:**
  * `TAB`: Sonraki mobilyaya geç (Berjer ➔ Lambader ➔ Masa ➔ Tasarım Kanepe ➔ Sehpa ➔ Saksı Bitkisi)
  * `B`: Stüdyo Tuvali ile Canlı Kamera arasında geçiş yap
  * `V`: Sağ üstteki küçük kamera monitörünü aç / kapat
  * `R`: 45° manuel döndür
  * `+` / `-`: Büyüt / Küçült
  * `C`: Renkleri sırayla değiştir
  * `M`: Renk menüsünü aç / kapat
  * `Q` veya `ESC`: Çıkış
