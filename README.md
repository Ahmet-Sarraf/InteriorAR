# InteriorAR 🛋️
### Temassız Mekansal Artırılmış Gerçeklik İç Mimari Asistanı
*(Touchless Spatial AR Interior Design Assistant)*

Bu proje, iç mimarların ve kullanıcıların boş mekanlarda herhangi bir fare veya klavye kullanmadan, yalnızca **doğal el hareketleri ve web kamerası** ile 3D mobilyaları odanın içine yerleştirmesini, boyutlandırmasını ve özelleştirmesini sağlayan bir bilgisayarlı görü ve artırılmış gerçeklik (AR) sistemidir.

---

## 🚀 Temel Özellikler

1. **Çimdikleme ile Tut ve Taşı (Pinch to Grab & Move):**
   * Başparmak ve işaret parmağı birleştiğinde ($d < 42\text{ px}$) mobilya kavranır ve el nereye giderse mobilya oraya taşınır.
2. **2 Saniyelik Dwell-Time ile Menü Tetikleme:**
   * İşaret parmağı mobilyanın üzerinde 1.8 saniye bekletildiğinde, parmağın etrafında 360° dairesel bir yükleme animasyonu döner ve özelleştirme menüsü açılır.
3. **Temassız Renk ve Döndürme Menüsü:**
   * Menü açıldığında, parmağınızı bir rengin (Kırmızı, Mavi, Yeşil, Bej, Koyu Gri) veya Döndürme (Rotate) butonunun üzerinde 0.8 saniye tutarak mobilyayı özelleştirebilirsiniz.
4. **İki Elle Büyütüp Küçültme (Two-Hand Scale):**
   * İki elinizi kameraya gösterip iki elinizle çimdik yaptığınızda ellerinizi açıp kapatarak mobilyanın boyutunu dinamik olarak ayarlayabilirsiniz.
5. **Gerçek Zamanlı 3D Model Render Motoru:**
   * Kenney açık kaynaklı mobilya kitindeki Wavefront `.obj` modellerini derinlik sıralaması (Painter's Algorithm) ve Lambertian aydınlatma ile canlı kamera üzerine render eder.

---

## 📁 Proje Yapısı

```
InteriorAR/
├── assets/
│   ├── models/            # 3D .obj ve .mtl dosyaları (Koltuk, Lamba, Masa)
│   └── 2d/                # 2D izometrik önizleme ve görsel varlıklar
├── src/
│   ├── hand_tracker.py    # MediaPipe el iskeleti (21 eklem noktası) takibi
│   ├── gesture.py         # Dwell-time, çimdikleme ve mesafe matematiği
│   ├── furniture.py       # 3D OBJ parser, perspektif projeksiyon ve render
│   └── ui.py              # Cam efektli HUD, radyal yükleme barı ve renk paleti
├── main.py                # Ana uygulama döngüsü
├── run.sh                 # Tek tıkla çalıştırma betiği
└── requirements.txt       # Gerekli kütüphaneler (OpenCV, MediaPipe, NumPy)
```

---

## 🕹️ Kontroller ve Kısayollar

* **Kamera / El Hareketleri:**
  * `Çimdik (Pinch)`: Eşyayı tut ve sürükle
  * `1.8 sn Üzerinde Bekle`: Renk / Ayar menüsünü aç
  * `0.8 sn Buton Üzerinde Bekle`: Rengi uygula veya 45° döndür
  * `İki El Çimdik`: İki el arasındaki mesafeyle eşyayı büyüt / küçült
* **Klavye Yedek Kısayolları:**
  * `TAB`: Sonraki mobilyaya geç (Koltuk ➔ Lambader ➔ Yemek Masası)
  * `R`: 45° manuel döndür
  * `+` / `-`: Büyüt / Küçült
  * `M`: Menüyü aç / kapat
  * `Q` veya `ESC`: Çıkış

---

## ⚡ Çalıştırma

Terminalde proje dizinine gidip:
```bash
./run.sh
```
veya
```bash
./.venv/bin/python3 main.py
```
komutunu çalıştırmanız yeterlidir.
