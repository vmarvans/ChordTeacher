import unittest

import cv2
import numpy as np

from goruntu.sap_tespiti import KlasikSapDedektoru

R = 2 ** (-1 / 12)   # komşu perde aralıkları oranı


def perde_konumlari(eşik_x, olcek_uzunluk, adet):
    """Eşikten n. perdeye uzaklık: L * (1 - 2^(-n/12))."""
    n = np.arange(1, adet + 1)
    return eşik_x + olcek_uzunluk * (1 - 2.0 ** (-n / 12))


ESIK_X = 1110   # perde formülündeki eşik konumu (sag)


def sentetik_sap(aci=0.0, el_kapali=(), esik=False):
    """Açık zemin üzerinde koyu klavye, parlak perde telleri ve teller içeren sentetik kare.

    esik=True: formülün eşik konumuna kalın beyaz eşik, ötesine koyu headstock ekler.
    """
    H, W = 720, 1280
    kare = np.full((H, W, 3), 170, np.uint8)
    ust, alt = 330, 390
    sol, sag = 250, 1150
    if esik:
        sag = ESIK_X
        cv2.rectangle(kare, (ESIK_X, ust - 8), (W, alt + 8), (15, 15, 15), -1)  # headstock
    cv2.rectangle(kare, (sol, ust), (sag, alt), (35, 30, 45), -1)            # klavye
    # Perdeler sağdaki eşikten sola doğru (kayıtlı fotoğraflardaki gibi);
    # ölçek uzunluğu 22 perdenin hepsi klavyeye sığacak şekilde seçildi
    olcek = (sag - sol - 10) / (1 - 2.0 ** (-22 / 12))
    xs = sag - perde_konumlari(0, olcek, 22)
    for i, x in enumerate(xs):
        if i in el_kapali:
            continue
        cv2.line(kare, (int(x), ust + 2), (int(x), alt - 2), (225, 225, 225), 2)
    if esik:
        cv2.rectangle(kare, (ESIK_X - 5, ust), (ESIK_X + 5, alt), (230, 230, 230), -1)  # eşik
    for k in range(6):                                                        # teller
        y = ust + 6 + k * (alt - ust - 12) // 5
        cv2.line(kare, (60, y), (W - 20, y), (200, 200, 200), 1)
    if aci:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), -aci, 1.0)
        kare = cv2.warpAffine(kare, M, (W, H), borderValue=(170, 170, 170))
    return kare, xs


class SapTespitiTesti(unittest.TestCase):
    def setUp(self):
        self.dedektor = KlasikSapDedektoru()

    def test_yatay_sapi_bulur(self):
        kare, xs = sentetik_sap()
        sap = self.dedektor.bul(kare)
        self.assertIsNotNone(sap)
        self.assertAlmostEqual(sap.aci, 0.0, delta=1.0)
        self.assertAlmostEqual(sap.kalinlik, 56, delta=8)            # 60 px klavye, perdeler 56 px
        self.assertGreaterEqual(sap.perde_sayisi, 18)
        # Dörtgen ilk ve son perdeyi kapsamalı
        self.assertAlmostEqual(sap.koseler[:, 0].min(), xs.min(), delta=6)
        self.assertAlmostEqual(sap.koseler[:, 0].max(), xs.max(), delta=6)

    def test_egik_sapin_acisini_bulur(self):
        kare, _ = sentetik_sap(aci=12.0)
        sap = self.dedektor.bul(kare)
        self.assertIsNotNone(sap)
        self.assertAlmostEqual(sap.aci, 12.0, delta=1.0)

    def test_elin_kapattigi_perdeleri_atlar(self):
        # Eşiğe yakın 4.-8. perdeler elin altında: uç perdeler yine de bulunmalı
        kare, xs = sentetik_sap(el_kapali=range(3, 8))
        sap = self.dedektor.bul(kare)
        self.assertIsNotNone(sap)
        self.assertAlmostEqual(sap.koseler[:, 0].max(), xs.max(), delta=6)

    def test_esigi_bulur_ve_dortgeni_esige_uzatir(self):
        kare, xs = sentetik_sap(esik=True)
        sap = self.dedektor.bul(kare)
        self.assertIsNotNone(sap)
        self.assertEqual(sap.esik_ucu, "son")          # aralıklar sağa doğru büyüyor
        self.assertTrue(sap.esik_bulundu)
        self.assertAlmostEqual(sap.koseler[:, 0].max(), ESIK_X, delta=4)

    def test_esik_yoksa_sadece_tarafini_bilir(self):
        kare, _ = sentetik_sap()                        # eşiğin ötesi açık renk zemin
        sap = self.dedektor.bul(kare)
        self.assertEqual(sap.esik_ucu, "son")
        self.assertFalse(sap.esik_bulundu)

    def test_sap_olmayan_karede_none(self):
        bos = np.full((720, 1280, 3), 128, np.uint8)
        self.assertIsNone(self.dedektor.bul(bos))


class DuzenliTarakTesti(unittest.TestCase):
    def test_manyetik_kenarlarini_disarida_birakir(self):
        perdeler = perde_konumlari(1000, -1700, 20)[::-1]             # artan sırada
        son_aralik = perdeler[1] - perdeler[0]
        # Klavye bitişiyle manyetik arasındaki boşluk ~1.5 perde aralığı; manyetiğin iki kenarı
        manyetik = perdeler[0] - son_aralik * np.array([1.5, 1.9, 4.0])
        x = np.sort(np.concatenate([manyetik, perdeler]))
        sonuc = KlasikSapDedektoru._duzenli_tarak(x)
        np.testing.assert_allclose(sonuc, perdeler)

    def test_aradaki_sahte_adayi_atlar(self):
        perdeler = np.sort(perde_konumlari(1000, -1700, 15))
        sahte = (perdeler[6] + perdeler[7]) / 2
        x = np.sort(np.append(perdeler, sahte))
        sonuc = KlasikSapDedektoru._duzenli_tarak(x)
        np.testing.assert_allclose(sonuc, perdeler)


if __name__ == "__main__":
    unittest.main()
