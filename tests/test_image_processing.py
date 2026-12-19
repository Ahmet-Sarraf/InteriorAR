"""Dijital görüntü işleme (düşük ışık CLAHE iyileştirme) birim testleri.

Kamera görüntüsünün parlaklık seviyesine göre CLAHE kontrast iyileştirmesinin
otomatik tetiklenmesini, aydınlık karelerde atlanmasını ve zorla/devre dışı bayraklarını doğrular.
"""

import unittest
import numpy as np
from src.image_processing import enhance_low_light_clahe


class TestDigitalImageProcessing(unittest.TestCase):
    """enhance_low_light_clahe fonksiyonunun eşik ve bayrak davranışlarını test eder."""

    def test_clahe_auto_triggers_on_dark_frame_and_skips_bright(self):
        """Karanlık karede CLAHE uygulanıp kontrastın arttığını, aydınlık karede ise çerçevenin değişmediğini doğrular."""
        # Karanlık kare: ortalama parlaklık eşiğin altında olduğundan CLAHE devreye girmeli
        dark = np.full((240, 320, 3), 28, dtype=np.uint8)
        dark[60:180, 80:240] = 52
        out_dark, applied_dark, luma_dark = enhance_low_light_clahe(dark)
        self.assertTrue(applied_dark)
        self.assertLess(luma_dark, 98.0)
        self.assertGreater(float(np.std(out_dark)), float(np.std(dark)))

        # Aydınlık kare: gereksiz işlem yapılmadan orijinal görüntü korunmalı
        bright = np.full((240, 320, 3), 185, dtype=np.uint8)
        out_bright, applied_bright, luma_bright = enhance_low_light_clahe(bright)
        self.assertFalse(applied_bright)
        self.assertGreater(luma_bright, 150.0)
        self.assertTrue(np.array_equal(out_bright, bright))

    def test_clahe_disable_and_force_flags(self):
        """disable=True ile iyileştirmenin kapatıldığını, force=True ile aydınlık karede bile çalıştığını doğrular."""
        dark = np.full((240, 320, 3), 28, dtype=np.uint8)
        out_dis, applied_dis, _ = enhance_low_light_clahe(dark, disable=True)
        self.assertFalse(applied_dis)
        self.assertTrue(np.array_equal(out_dis, dark))

        bright = np.full((240, 320, 3), 185, dtype=np.uint8)
        _, applied_force, _ = enhance_low_light_clahe(bright, force=True)
        self.assertTrue(applied_force)


if __name__ == "__main__":
    unittest.main()
