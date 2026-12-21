import unittest

import numpy as np

from cekirdek.geometri import homografi_hesapla, noktalari_donustur
from cekirdek.sap import SapBolgesi


class HomografiTesti(unittest.TestCase):
    def test_kose_noktalarini_hedefe_tasir(self):
        kaynak = np.array([[10, 20], [400, 50], [390, 110], [15, 90]], dtype=float)
        hedef = np.array([[0, 0], [599, 0], [599, 99], [0, 99]], dtype=float)
        H = homografi_hesapla(kaynak, hedef)
        np.testing.assert_allclose(noktalari_donustur(H, kaynak), hedef, atol=1e-6)

    def test_ters_donusum_geri_getirir(self):
        kaynak = np.array([[0, 0], [100, 10], [95, 60], [5, 50]], dtype=float)
        hedef = np.array([[0, 0], [200, 0], [200, 40], [0, 40]], dtype=float)
        H = homografi_hesapla(kaynak, hedef)
        nokta = np.array([[50, 30]], dtype=float)
        geri = noktalari_donustur(np.linalg.inv(H), noktalari_donustur(H, nokta))
        np.testing.assert_allclose(geri, nokta, atol=1e-6)

    def test_dort_nokta_disinda_hata_verir(self):
        with self.assertRaises(ValueError):
            homografi_hesapla(np.zeros((3, 2)), np.zeros((3, 2)))


class SapBolgesiTesti(unittest.TestCase):
    def setUp(self):
        # 300 px uzunluğunda, 30 px kalınlığında yatay bir sap
        self.sap = SapBolgesi(koseler=[[100, 200], [400, 200], [400, 230], [100, 230]], aci=0.0)

    def test_uzunluk_ve_kalinlik(self):
        self.assertAlmostEqual(self.sap.uzunluk, 300)
        self.assertAlmostEqual(self.sap.kalinlik, 30)

    def test_duz_boyut_en_boy_oranini_korur(self):
        self.assertEqual(self.sap.duz_boyut(60), (600, 60))

    def test_kalinlamasina_genislet_sadece_kalinligi_degistirir(self):
        genis = self.sap.kalinlamasina_genislet(0.1)
        self.assertAlmostEqual(genis.kalinlik, 36)      # 30 + 2 * 3
        self.assertAlmostEqual(genis.uzunluk, 300)
        np.testing.assert_allclose(genis.koseler[0], [100, 197])
        self.assertAlmostEqual(self.sap.kalinlik, 30)   # orijinal değişmez

    def test_duz_noktalar_kameraya_geri_tasinir(self):
        g, y = self.sap.duz_boyut(60)
        # Düz görüntünün sol üst ve sağ alt köşeleri kameradaki köşelere denk gelmeli
        kamera = self.sap.kameraya_tasi([[0, 0], [g - 1, y - 1]], g, y)
        np.testing.assert_allclose(kamera, [[100, 200], [400, 230]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
