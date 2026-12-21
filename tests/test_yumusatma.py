import unittest

import numpy as np

from cekirdek.sap import SapBolgesi
from cekirdek.yumusatma import EsikHafizasi, SapYumusatici

TEMEL = np.array([[100, 200], [700, 200], [700, 240], [100, 240]], dtype=float)


def sap(kayma=(0.0, 0.0)):
    return SapBolgesi(koseler=TEMEL + np.asarray(kayma), aci=0.0)


class SapYumusaticiTesti(unittest.TestCase):
    def test_titremeyi_azaltir(self):
        rng = np.random.default_rng(0)
        y = SapYumusatici()
        ham, yumusak = [], []
        for _ in range(100):
            olcum = sap(rng.normal(0, 3, size=2))      # ±3 px titreme
            ham.append(olcum.koseler[0])
            yumusak.append(y.guncelle(olcum).koseler[0])
        self.assertLess(np.std(yumusak[10:], axis=0).max(), 0.6 * np.std(ham[10:], axis=0).max())

    def test_tek_karelik_sicramayi_yok_sayar(self):
        y = SapYumusatici()
        for _ in range(5):
            y.guncelle(sap())
        sonuc = y.guncelle(sap((400, 0)))               # tek karelik hatalı ölçüm
        np.testing.assert_allclose(sonuc.koseler, TEMEL, atol=1e-6)

    def test_suren_hareketi_kabul_eder(self):
        y = SapYumusatici(onay_kare=3)
        y.guncelle(sap())
        for _ in range(3):
            sonuc = y.guncelle(sap((400, 0)))           # gitar gerçekten yer değiştirdi
        np.testing.assert_allclose(sonuc.koseler, TEMEL + [400, 0], atol=1e-6)

    def test_kisa_kayipta_son_konumu_tutar_uzunda_birakir(self):
        y = SapYumusatici(max_kayip_kare=3)
        y.guncelle(sap())
        for _ in range(3):
            self.assertIsNotNone(y.guncelle(None))
        self.assertIsNone(y.guncelle(None))

    def test_esik_gorunup_kayboldugunda_uc_atlamaz(self):
        # Eşik bulunan karede sap 600 px, bulunamayan karede (eşik elin altında) 540 px
        uzun = SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True)
        kisa_k = TEMEL.copy(); kisa_k[[1, 2], 0] = 640
        kisa = SapBolgesi(koseler=kisa_k, aci=0.0, esik_ucu="son", esik_bulundu=False)
        y = SapYumusatici()
        uclar = [y.guncelle(uzun if i % 2 == 0 else kisa).koseler[1, 0] for i in range(20)]
        np.testing.assert_allclose(uclar, 700, atol=1e-6)

    def test_esik_hafizasi_gitarla_birlikte_hareket_eder(self):
        perdeler = np.column_stack([np.linspace(150, 650, 8), np.full(8, 220.0)])
        y = SapYumusatici(min_alfa=1.0, max_alfa=1.0)   # yumuşatmayı kapat, sadece hafızayı dene
        y.guncelle(SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True,
                              perdeler=perdeler))
        # Gitar (15, 5) kaydı, eşik elin altında: perdeler de aynı kadar kaydı
        kisa_k = TEMEL + [15, 5]; kisa_k[[1, 2], 0] = 640 + 15
        sonuc = y.guncelle(SapBolgesi(koseler=kisa_k, aci=0.0, esik_ucu="son",
                                      perdeler=perdeler[:6] + [15, 5]))
        np.testing.assert_allclose(sonuc.koseler[1], [715, 205], atol=1e-6)
        self.assertTrue(sonuc.esik_bulundu)

    def test_govde_ucu_oynasa_da_esik_ucu_yerinde_kalir(self):
        # Sağ el gövde tarafındaki perdeleri kapatıp açıyor: gövde ucu 100 <-> 250
        h = EsikHafizasi()
        h.uygula(SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True))
        k = TEMEL.copy(); k[[0, 3], 0] = 250; k[[1, 2], 0] = 640
        sonuc = h.uygula(SapBolgesi(koseler=k, aci=0.0, esik_ucu="son"))
        self.assertAlmostEqual(sonuc.koseler[1, 0], 700, delta=1e-6)
        self.assertAlmostEqual(sonuc.koseler[0, 0], 250, delta=1e-6)

    def test_esik_hafizasi_suresi_dolunca_birakir(self):
        y = SapYumusatici(min_alfa=1.0, max_alfa=1.0, esik_hafiza_kare=3)
        y.guncelle(SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True))
        kisa_k = TEMEL.copy(); kisa_k[[1, 2], 0] = 640
        for _ in range(4):
            sonuc = y.guncelle(SapBolgesi(koseler=kisa_k, aci=0.0, esik_ucu="son"))
        self.assertAlmostEqual(sonuc.koseler[1, 0], 640)
        self.assertFalse(sonuc.esik_bulundu)

    def test_tek_yanlis_esik_tespiti_ucu_kaydirmaz(self):
        # Arada bir, 1. perde teli eşik sanılıyor (sap 60 px kısa ölçülüyor ama "eşik bulundu")
        dogru = SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True)
        yanlis_k = TEMEL.copy(); yanlis_k[[1, 2], 0] = 640
        yanlis = SapBolgesi(koseler=yanlis_k, aci=0.0, esik_ucu="son", esik_bulundu=True)
        y = SapYumusatici(min_alfa=1.0, max_alfa=1.0)
        for i in range(30):
            sonuc = y.guncelle(yanlis if i % 5 == 4 else dogru)
            self.assertAlmostEqual(sonuc.koseler[1, 0], 700, delta=1e-6)

    def test_iceride_bulunan_esik_ancak_surerse_kabul_edilir(self):
        h = EsikHafizasi(ic_onay=3)
        h.uygula(SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True))
        k = TEMEL.copy(); k[[1, 2], 0] = 640
        iceride = SapBolgesi(koseler=k, aci=0.0, esik_ucu="son", esik_bulundu=True)
        uclar = [h.uygula(iceride).koseler[1, 0] for _ in range(4)]
        self.assertEqual(uclar, [700, 700, 640, 640])

    def test_sap_hafizanin_otesine_uzanirsa_hafiza_silinir(self):
        h = EsikHafizasi(uzun_onay=3)
        k = TEMEL.copy(); k[[1, 2], 0] = 640
        h.uygula(SapBolgesi(koseler=k, aci=0.0, esik_ucu="son", esik_bulundu=True))
        uzun = SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son")       # 700'e kadar perde var
        for _ in range(3):
            sonuc = h.uygula(uzun)
            self.assertAlmostEqual(sonuc.koseler[1, 0], 700, delta=1e-6)  # asla kısaltmaz
        self.assertFalse(h.dolu)
        self.assertFalse(sonuc.esik_bulundu)

    def test_yon_tahmini_sasinca_hafizadaki_tarafi_kullanir(self):
        y = SapYumusatici(min_alfa=1.0, max_alfa=1.0)
        y.guncelle(SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True))
        kisa_k = TEMEL.copy(); kisa_k[[1, 2], 0] = 640
        sonuc = y.guncelle(SapBolgesi(koseler=kisa_k, aci=0.0, esik_ucu="bas"))  # az perde, yön şaştı
        self.assertEqual(sonuc.esik_ucu, "son")
        self.assertAlmostEqual(sonuc.koseler[1, 0], 700, delta=1e-6)

    def test_esik_bilgisini_son_olcumden_alir(self):
        y = SapYumusatici()
        y.guncelle(sap())
        olcum = SapBolgesi(koseler=TEMEL, aci=0.0, esik_ucu="son", esik_bulundu=True)
        self.assertTrue(y.guncelle(olcum).esik_bulundu)


if __name__ == "__main__":
    unittest.main()
