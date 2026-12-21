import unittest

import numpy as np

from cekirdek.perdeler import (PerdeTakipcisi, perde_cizgisi, perde_kesri, perdeleri_numarala,
                               sap_perdelerini_numarala)
from cekirdek.sap import SapBolgesi


def konumlar(numaralar, A=1500.0, B=0.0):
    f = perde_kesri(np.asarray(numaralar))
    return A * f / (1 + B * f)


class PerdeNumaralandirmaTesti(unittest.TestCase):
    def test_tum_perdeler_gorunurken(self):
        n = np.arange(1, 20)
        model = perdeleri_numarala(konumlar(n))
        np.testing.assert_array_equal(model.numaralar, n)
        self.assertAlmostEqual(model.A, 1500, delta=1e-6)

    def test_perspektifli(self):
        for B in (-0.3, 0.3):
            n = np.arange(1, 18)
            model = perdeleri_numarala(konumlar(n, B=B))
            np.testing.assert_array_equal(model.numaralar, n)
            self.assertAlmostEqual(model.B, B, delta=1e-6)

    def test_el_ilk_perdeleri_kapatinca_numaralar_kaymaz(self):
        n = np.array([4, 5, 6, 9, 10, 11, 12, 13, 15, 16])      # 1-3, 7-8, 14 elin altında
        rng = np.random.default_rng(1)
        u = konumlar(n, B=0.15) + rng.normal(0, 1.5, len(n))     # 1.5 px gürültü
        model = perdeleri_numarala(rng.permutation(u))
        self.assertIsNotNone(model)
        np.testing.assert_array_equal(np.sort(model.numaralar), n)

    def test_sahte_aday_eslenmez(self):
        n = np.arange(1, 14)
        u = np.concatenate([konumlar(n), [(konumlar(5) + konumlar(6)) / 2]])  # iki perde arası
        model = perdeleri_numarala(u)
        np.testing.assert_array_equal(model.numaralar[:-1], n)
        self.assertEqual(model.numaralar[-1], -1)

    def test_esik_birkac_piksel_sasmissa_perdeler_duzeltir(self):
        # Gerçek eşik, ölçülenden 12 px içeride; güçlü perspektif (videodaki gibi)
        n = np.arange(1, 21)
        model = perdeleri_numarala(konumlar(n, A=1300, B=0.7) + 12)
        np.testing.assert_array_equal(model.numaralar, n)
        self.assertAlmostEqual(model.C, 12, delta=0.5)

    def test_az_perde_varsa_numaralamaz(self):
        self.assertIsNone(perdeleri_numarala(konumlar([3, 4])))


class PerdeTakipcisiTesti(unittest.TestCase):
    KOSELER = np.array([[100, 200], [1300, 200], [1300, 260], [100, 260]], dtype=float)

    def sap(self, n):
        perdeler = np.column_stack([1300 - konumlar(n), np.full(len(n), 230.0)])
        return SapBolgesi(koseler=self.KOSELER, aci=0.0, esik_ucu="son",
                          esik_bulundu=True, perdeler=perdeler)

    def test_kisa_kayipta_son_modeli_tutar(self):
        t = PerdeTakipcisi(max_kayip_kare=2)
        ilk = t.guncelle(self.sap(np.arange(1, 15)))
        self.assertIs(t.guncelle(None), ilk)
        self.assertIs(t.guncelle(None), ilk)
        self.assertIsNone(t.guncelle(None))

    def test_numaralar_kareler_arasinda_tutarli(self):
        t = PerdeTakipcisi()
        rng = np.random.default_rng(3)
        for _ in range(20):
            gorulen = np.sort(rng.choice(np.arange(1, 20), size=8, replace=False))
            model = t.guncelle(self.sap(gorulen))
            np.testing.assert_array_equal(model.numaralar, gorulen)


class SapIleNumaralandirmaTesti(unittest.TestCase):
    # Yatay sap, eşik sağda (x=1300), gövde solda; eksen sağdan sola
    KOSELER = np.array([[100, 200], [1300, 200], [1300, 260], [100, 260]], dtype=float)

    def sap(self, n, esik_bulundu=True):
        perdeler = np.column_stack([1300 - konumlar(n), np.full(len(n), 230.0)])
        return SapBolgesi(koseler=self.KOSELER, aci=0.0, esik_ucu="son",
                          esik_bulundu=esik_bulundu, perdeler=perdeler)

    def test_goruntudeki_perdeleri_numaralar(self):
        n = np.arange(2, 16)
        model = sap_perdelerini_numarala(self.sap(n))
        np.testing.assert_array_equal(model.numaralar, n)

    def test_esik_bilinmiyorsa_numaralamaz(self):
        self.assertIsNone(sap_perdelerini_numarala(self.sap(np.arange(2, 16), esik_bulundu=False)))

    def test_perde_cizgisi_dogru_yerde(self):
        sap = self.sap(np.arange(1, 12))
        ust, alt = perde_cizgisi(sap, 300.0)
        np.testing.assert_allclose(ust, [1000, 200])
        np.testing.assert_allclose(alt, [1000, 260])


if __name__ == "__main__":
    unittest.main()
