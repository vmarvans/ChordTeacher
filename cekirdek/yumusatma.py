"""
Sap kutusunun kareden kareye titrememesi için yumuşatma.

- köşelere üstel ortalama (hareket büyükse daha hızlı takip eder)
- tek karelik sıçramaları yok say, sürerse kabul et
- sap birkaç kare kaybolursa son konumu göster
- eşik elin altında kalınca yerini hatırla
"""

from dataclasses import replace
from typing import Optional

import numpy as np

from cekirdek.sap import SON, SapBolgesi


class EsikHafizasi:
    """Eşiğin görüntüdeki yerini hatırlar.

    Eşik görünmeyen karelerde kutuyu hatırlanan eşiğe kadar uzatır. Gitar
    hareket ederse hafızayı perdelerin kaymasına göre kaydırır.

    - Daha içeride bulunan eşik (1. perde eşik sanılmış olabilir) ancak
      ic_onay kare sürerse kabul edilir.
    - Sap hafızadaki eşiği geçiyorsa uzun_onay kare sonra hafıza silinir.
    - Eşik max_yas kare görünmezse hafıza silinir.
    """

    def __init__(self, max_yas=45, ic_onay=3, uzun_onay=5, tolerans=0.3):
        self.max_yas = max_yas
        self.ic_onay = ic_onay
        self.uzun_onay = uzun_onay
        self.tolerans = tolerans
        self.sifirla()

    def sifirla(self):
        self.esik_ucu: Optional[str] = None
        self._esik: Optional[np.ndarray] = None      # eşiğin üst ve alt köşesi
        self._onceki_perdeler: Optional[np.ndarray] = None
        self.yas = 0
        self._ic_sayac = 0
        self._uzun_sayac = 0

    @property
    def dolu(self) -> bool:
        return self._esik is not None

    def uygula(self, olcum: SapBolgesi) -> SapBolgesi:
        self._hareketi_uygula(olcum.perdeler)
        # az perde görünce yön şaşabiliyor, hafızadakine güven
        uc = self.esik_ucu if self.dolu else olcum.esik_ucu
        if uc is None:
            return olcum
        govde, esik = self._uc_koseleri(uc)
        k = olcum.koseler
        tolerans = self.tolerans * olcum.kalinlik

        if olcum.esik_bulundu and olcum.esik_ucu == uc:
            if self.dolu and self._ileride(k, govde, esik) < -tolerans:
                self._ic_sayac += 1
                if self._ic_sayac < self.ic_onay:
                    return self._kur(olcum, uc)      # henüz emin değiliz
            self.esik_ucu = uc
            self._esik = k[list(esik)].copy()
            self.yas = self._ic_sayac = self._uzun_sayac = 0
            return olcum

        self._ic_sayac = 0
        if not self.dolu:
            return olcum
        self.yas += 1
        if self.yas > self.max_yas:
            self.sifirla()
            return olcum
        if self._ileride(k, govde, esik) > tolerans:
            self._uzun_sayac += 1
            if self._uzun_sayac >= self.uzun_onay:
                self.sifirla()
                return olcum
        else:
            self._uzun_sayac = 0
        return self._kur(olcum, uc)

    def _ileride(self, k, govde, esik) -> float:
        """Ölçülen uç hafızadaki eşiği kaç piksel geçiyor"""
        farklar = []
        for i, (g, e) in enumerate(zip(govde, esik)):
            yon = self._birim(k[e] - k[g])
            farklar.append(float(np.dot(k[e] - self._esik[i], yon)))
        return float(np.mean(farklar))

    def _kur(self, olcum: SapBolgesi, uc: str) -> SapBolgesi:
        """Kutunun eşik ucunu hafızadaki eşiğe uzatır (kısaltmaz)"""
        govde, esik = self._uc_koseleri(uc)
        k = olcum.koseler
        yeni = k.copy()
        for i, (g, e) in enumerate(zip(govde, esik)):
            yon = self._birim(k[e] - k[g])
            boy = float(np.dot(self._esik[i] - k[g], yon))
            yeni[e] = k[g] + yon * max(boy, float(np.linalg.norm(k[e] - k[g])))
        return replace(olcum, koseler=yeni, esik_ucu=uc, esik_bulundu=True)

    def _hareketi_uygula(self, perdeler: np.ndarray):
        """Perdeler ne kadar kaydıysa hafızadaki eşiği de o kadar kaydır"""
        onceki, self._onceki_perdeler = self._onceki_perdeler, perdeler.copy()
        if self._esik is None or onceki is None or len(onceki) < 3 or len(perdeler) < 3:
            return
        mesafe = np.linalg.norm(perdeler[:, None, :] - onceki[None, :, :], axis=2)
        en_yakin = mesafe.argmin(axis=1)
        karsilikli = mesafe.argmin(axis=0)[en_yakin] == np.arange(len(perdeler))
        # çok kaydıysa yanlış perdeyle eşleşebilir
        sinir = 0.4 * np.linalg.norm(np.diff(onceki, axis=0), axis=1).min()
        uygun = karsilikli & (mesafe[np.arange(len(perdeler)), en_yakin] < sinir)
        if uygun.sum() < 3:
            return
        self._esik = self._esik + np.median(perdeler[uygun] - onceki[en_yakin[uygun]], axis=0)

    @staticmethod
    def _birim(v):
        return v / max(float(np.linalg.norm(v)), 1e-6)

    @staticmethod
    def _uc_koseleri(esik_ucu):
        """(gövde köşeleri, eşik köşeleri), ikisi de (üst, alt)"""
        if esik_ucu == SON:
            return (0, 3), (1, 2)
        return (1, 2), (0, 3)


class SapYumusatici:
    def __init__(self, min_alfa=0.25, max_alfa=0.8, max_kayip_kare=8,
                 sicrama_orani=0.25, onay_kare=3, esik_hafiza_kare=45):
        self.min_alfa = min_alfa
        self.max_alfa = max_alfa
        self.max_kayip_kare = max_kayip_kare
        self.sicrama_orani = sicrama_orani      # sap boyunun bu kadarı kayarsa sıçrama
        self.onay_kare = onay_kare              # sıçrama bu kadar sürerse gerçek
        self.esik_hafizasi = EsikHafizasi(max_yas=esik_hafiza_kare)
        self.sifirla()

    def sifirla(self):
        self._mevcut: Optional[SapBolgesi] = None
        self._kayip = 0
        self._sicrama_sayisi = 0
        self.esik_hafizasi.sifirla()

    def guncelle(self, olcum: Optional[SapBolgesi]) -> Optional[SapBolgesi]:
        if olcum is None:
            self._kayip += 1
            if self._kayip > self.max_kayip_kare:
                self.sifirla()
            return self._mevcut

        self._kayip = 0
        olcum = self.esik_hafizasi.uygula(olcum)
        if self._mevcut is None:
            self._mevcut = olcum
            return self._mevcut

        kayma = self._kayma(self._mevcut, olcum)
        if kayma > self.sicrama_orani:
            self._sicrama_sayisi += 1
            if self._sicrama_sayisi < self.onay_kare:
                return self._mevcut
            self._mevcut = olcum                  # gitar gerçekten oynamış
            self._sicrama_sayisi = 0
            return self._mevcut

        self._sicrama_sayisi = 0
        alfa = float(np.clip(self.min_alfa + 3 * kayma, self.min_alfa, self.max_alfa))
        koseler = (1 - alfa) * self._mevcut.koseler + alfa * olcum.koseler
        aci = (1 - alfa) * self._mevcut.aci + alfa * olcum.aci
        self._mevcut = replace(olcum, koseler=koseler, aci=aci)
        return self._mevcut

    @staticmethod
    def _kayma(eski: SapBolgesi, yeni: SapBolgesi) -> float:
        """En çok kayan köşe / sap boyu"""
        en_buyuk = np.max(np.linalg.norm(yeni.koseler - eski.koseler, axis=1))
        return float(en_buyuk / max(eski.uzunluk, 1e-6))
