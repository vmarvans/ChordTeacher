import unittest

import numpy as np

from cekirdek.akorlar import AKORLAR, CALINMAZ
from cekirdek.perdeler import PerdeModeli
from cekirdek.sap import SapBolgesi
from cekirdek.teller import VARSAYILAN_TELLER, TelTakipcisi, basma_yeri, klavye_noktasi
from goruntu.sap_tespiti import KlasikSapDedektoru
from goruntu.tel_tespiti import tel_kesirlerini_olc
from tests.test_sap_tespiti import sentetik_sap

# yatay sap, eşik sağda (x=1300), üst kenar y=200, alt kenar y=260
KOSELER = np.array([[100, 200], [1300, 200], [1300, 260], [100, 260]], dtype=float)
SAP = SapBolgesi(koseler=KOSELER, aci=0.0, esik_ucu="son", esik_bulundu=True)


class TelTakipcisiTesti(unittest.TestCase):
    def test_olcum_yokken_varsayilan(self):
        np.testing.assert_allclose(TelTakipcisi().kesirler, VARSAYILAN_TELLER)

    def test_tek_kotu_olcum_sonucu_bozmaz(self):
        t = TelTakipcisi()
        iyi = np.linspace(0.05, 0.93, 6)
        for _ in range(5):
            t.guncelle(iyi)
        t.guncelle(iyi - 0.17)                       # bir tel kaymış ölçüm
        t.guncelle(None)                             # ölçüm yok
        np.testing.assert_allclose(t.kesirler, iyi)


class KlavyeNoktasiTesti(unittest.TestCase):
    def test_tel_ve_perde_yeri(self):
        # eşikten 300 px, tam ortadaki tel
        np.testing.assert_allclose(klavye_noktasi(SAP, 300.0, 0.5), [1000, 230])
        # en üst tel üst kenarda
        np.testing.assert_allclose(klavye_noktasi(SAP, 0.0, 0.0), [1300, 200])

    def test_basma_yeri_iki_perde_arasinda(self):
        model = PerdeModeli(A=1000.0, B=0.0, numaralar=np.array([1]), hata=0.0)
        u = basma_yeri(model, 3)
        self.assertGreater(u, model.konum(2))
        self.assertLess(u, model.konum(3))
        self.assertGreater(u - model.konum(2), model.konum(3) - u)   # bastığı perdeye yakın

    def test_birinci_perde_esikle_arasinda(self):
        model = PerdeModeli(A=1000.0, B=0.0, numaralar=np.array([1]), hata=0.0)
        u = basma_yeri(model, 1)
        self.assertTrue(0 < u < model.konum(1))


class AkorTablosuTesti(unittest.TestCase):
    def test_akorlar_gecerli(self):
        for akor in AKORLAR:
            for perde, parmak in zip(akor.perdeler, akor.parmaklar):
                self.assertTrue(perde == CALINMAZ or 0 <= perde <= 5, akor.ad)
                if perde <= 0:
                    self.assertEqual(parmak, 0, akor.ad)       # boş/çalınmayan tele parmak yok
                else:
                    self.assertIn(parmak, (1, 2, 3, 4), akor.ad)

    def test_bilinen_akorlar(self):
        akorlar = {a.ad: a.perdeler for a in AKORLAR}
        self.assertEqual(akorlar["C"], (-1, 3, 2, 0, 1, 0))
        self.assertEqual(akorlar["G"], (3, 2, 0, 0, 0, 3))
        self.assertEqual(akorlar["Em"], (0, 2, 2, 0, 0, 0))


class TelTespitiTesti(unittest.TestCase):
    def test_sentetik_telleri_bulur(self):
        kare, _ = sentetik_sap()
        sap = KlasikSapDedektoru().bul(kare)
        kesirler = tel_kesirlerini_olc(kare, sap)
        self.assertIsNotNone(kesirler)
        # sentetikte teller y=336..384; kesir, bulunan kutunun kenarlarına göre
        ust, alt = sap.koseler[0, 1], sap.koseler[3, 1]
        beklenen = (np.array([336, 345, 355, 364, 374, 384]) - ust) / (alt - ust)
        np.testing.assert_allclose(kesirler, beklenen, atol=0.04)


if __name__ == "__main__":
    unittest.main()
