"""
Görülen perde tellerine eşikten başlayarak numara verir.

n. perdenin eşiğe uzaklığı: L * (1 - 2^(-n/12)). Buna f_n diyoruz.
Kamera sapa eğik baktığı için görüntüde konum şöyle oluyor:

    u_n = (C + A * f_n) / (1 + B * f_n)

A: ölçek, B: perspektif, C: eşiğin ölçüldüğü yerden ne kadar kaydığı.
Denklem A, B, C'ye göre doğrusal, numaralar belliyse lstsq ile çözülüyor.

Numaraları bulmak için: art arda 2-3 perdeye "bunlar n, n+1, ..." deyip
modeli çöz, en çok perdeye uyanı seç.
"""

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from cekirdek.sap import BAS, SapBolgesi

MAX_PERDE = 22


def perde_kesri(n):
    """n. perdenin eşiğe uzaklığının tel boyuna oranı."""
    return 1.0 - 2.0 ** (-np.asarray(n, dtype=np.float64) / 12.0)


@dataclass(frozen=True)
class PerdeModeli:
    A: float                    # ölçek (piksel)
    B: float                    # perspektif katsayısı
    numaralar: np.ndarray       # görülen her perdenin numarası, uymayan -1
    hata: float                 # ortalama sapma (perde aralığına oranla)
    C: float = 0.0              # eşik kayması (piksel)

    def konum(self, n) -> np.ndarray:
        """n. perdenin eşiğe uzaklığı (piksel)"""
        f = perde_kesri(n)
        return (self.C + self.A * f) / (1.0 + self.B * f)

    @property
    def parametreler(self) -> tuple[float, float, float]:
        return self.A, self.B, self.C

    @property
    def eslesen_sayisi(self) -> int:
        return int((self.numaralar > 0).sum())


# perde yeri ~1.5 px, eşik ise ilk perde aralığının ~%20'si kadar şaşabiliyor
_PERDE_SAPMASI = 1.5
_ESIK_SAPMA_ORANI = 0.2


def _coz(u, f, esik_agirligi=None):
    """(A, B, C) çözümü. esik_agirligi None ise C=0, değilse C sıfıra doğru çekilir."""
    if esik_agirligi is None:
        M = np.column_stack([f, -f * u])
        (A, B), *_ = np.linalg.lstsq(M, u, rcond=None)
        return float(A), float(B), 0.0
    M = np.column_stack([f, -f * u, np.ones_like(f)])
    M = np.vstack([M, [0.0, 0.0, esik_agirligi]])
    (A, B, C), *_ = np.linalg.lstsq(M, np.append(u, 0.0), rcond=None)
    return float(A), float(B), float(C)


def _esle(u, A, B, C, max_perde, tolerans):
    """Her ölçümü en yakın perdeye eşler -> (numaralar, sapmalar)"""
    n = np.arange(1, max_perde + 1)
    f = perde_kesri(n)
    tahmin = (C + A * f) / (1 + B * f)
    # her perdenin komşularına ortalama aralığı
    sinirlar = np.concatenate([[C], tahmin, [2 * tahmin[-1] - tahmin[-2]]])
    aralik = np.maximum((sinirlar[2:] - sinirlar[:-2]) / 2, 1e-6)

    en_yakin = np.abs(u[:, None] - tahmin[None, :]).argmin(axis=1)
    sapma = np.abs(u - tahmin[en_yakin]) / aralik[en_yakin]
    numaralar = np.where(sapma <= tolerans, n[en_yakin], -1)

    # aynı perdeye iki ölçüm düşerse yakın olan kalsın
    for k in np.unique(numaralar[numaralar > 0]):
        ayni = np.flatnonzero(numaralar == k)
        if len(ayni) > 1:
            numaralar[ayni[ayni != ayni[sapma[ayni].argmin()]]] = -1
    return numaralar, sapma


def _ilk_aralik(A, B, C):
    f1 = perde_kesri(1)
    return max(abs((C + A * f1) / (1 + B * f1) - C), 1e-6)


def _puan(u, A, B, C, max_perde, tolerans):
    numaralar, sapma = _esle(u, A, B, C, max_perde, tolerans)
    eslesen = numaralar > 0
    if not eslesen.any():
        return -np.inf
    esik_cezasi = (C / (_ESIK_SAPMA_ORANI * _ilk_aralik(A, B, C))) ** 2 / 2
    return eslesen.sum() - sapma[eslesen].mean() - abs(B) - esik_cezasi


def _iyilestir(u, A, B, C, max_perde, tolerans, max_perspektif, min_eslesen, tekrar=4):
    for _ in range(tekrar):
        numaralar, _ = _esle(u, A, B, C, max_perde, tolerans)
        eslesen = numaralar > 0
        if eslesen.sum() < min_eslesen:
            return None
        agirlik = _PERDE_SAPMASI / (_ESIK_SAPMA_ORANI * _ilk_aralik(A, B, C))
        A2, B2, C2 = _coz(u[eslesen], perde_kesri(numaralar[eslesen]), agirlik)
        if A2 <= 0 or abs(B2) > max_perspektif:
            break
        A, B, C = A2, B2, C2
    return A, B, C


def _varsayimlar(u, max_perde):
    """Art arda 2 ve 3 perdeden çıkan tüm (A, B, C) adayları"""
    sonuc = []
    for uzunluk in (2, 3):
        if len(u) < uzunluk:
            continue
        n = np.arange(1, max_perde + 2 - uzunluk)
        f = perde_kesri(n[:, None] + np.arange(uzunluk)[None, :])           # (K, L)
        pencereler = np.lib.stride_tricks.sliding_window_view(u, uzunluk)  # (W, L)
        F = np.broadcast_to(f[None], (len(pencereler), *f.shape)).reshape(-1, uzunluk)
        U = np.repeat(pencereler, len(n), axis=0)
        # [f, -f*u, 1] . [A, B, C] = u   (iki perdede C=0)
        M = np.stack([F, -F * U, np.ones_like(F)], axis=2)
        if uzunluk == 2:
            M = M[:, :, :2]
        with np.errstate(all="ignore"):
            try:
                x = np.linalg.solve(M, U[..., None])[..., 0]
            except np.linalg.LinAlgError:
                continue
        if uzunluk == 2:
            x = np.column_stack([x, np.zeros(len(x))])
        sonuc.append(x)
    if not sonuc:
        return np.zeros((0, 3))
    P = np.vstack(sonuc)
    return P[np.isfinite(P).all(axis=1)]


def _toplu_puan(u, P, max_perde, tolerans):
    """_puan'ın hızlı, toplu hali"""
    if len(P) == 0:
        return np.zeros(0)
    A, B, C = P[:, 0:1], P[:, 1:2], P[:, 2:3]
    f = perde_kesri(np.arange(1, max_perde + 1))[None, :]
    tahmin = (C + A * f) / (1 + B * f)                                    # (H, P)
    sinirlar = np.concatenate([C, tahmin, 2 * tahmin[:, -1:] - tahmin[:, -2:-1]], axis=1)
    aralik = np.maximum((sinirlar[:, 2:] - sinirlar[:, :-2]) / 2, 1e-6)
    fark = np.abs(u[None, :, None] - tahmin[:, None, :])                   # (H, N, P)
    en_yakin = fark.argmin(axis=2)                                         # (H, N)
    h = np.arange(len(P))[:, None]
    sapma = fark[h, np.arange(len(u))[None, :], en_yakin] / aralik[h, en_yakin]
    eslesen = sapma <= tolerans
    # kaç farklı perde eşleşti
    isaret = np.zeros((len(P), max_perde), dtype=bool)
    isaret[np.broadcast_to(h, en_yakin.shape)[eslesen], en_yakin[eslesen]] = True
    sayi = isaret.sum(axis=1)
    ort_sapma = np.where(eslesen.any(axis=1),
                         (sapma * eslesen).sum(axis=1) / np.maximum(eslesen.sum(axis=1), 1), 1.0)
    f1 = perde_kesri(1)
    ilk = np.maximum(np.abs((C[:, 0] + A[:, 0] * f1) / (1 + B[:, 0] * f1) - C[:, 0]), 1e-6)
    esik_cezasi = (C[:, 0] / (_ESIK_SAPMA_ORANI * ilk)) ** 2 / 2
    puan = sayi - ort_sapma - np.abs(B[:, 0]) - esik_cezasi
    return np.where(sayi > 0, puan, -np.inf)


def perdeleri_numarala(perde_u, max_perde: int = MAX_PERDE, tolerans: float = 0.25,
                       max_perspektif: float = 1.2, min_eslesen: int = 3,
                       onceki: Optional[tuple[float, float, float]] = None,
                       onceki_avantaji: float = 2.0, iyilestirilecek: int = 5) -> Optional[PerdeModeli]:
    """perde_u: perdelerin eşiğe uzaklıkları (piksel).

    onceki: önceki karenin (A, B, C)'si. Ona biraz avantaj veriyoruz ki
    numaralar kareden kareye zıplamasın.
    """
    u_hepsi = np.asarray(perde_u, dtype=np.float64)
    gecerli = u_hepsi > 0
    u = np.sort(u_hepsi[gecerli])
    if len(u) < min_eslesen:
        return None

    # adayları puanla, en iyi birkaçını iyileştir
    P = _varsayimlar(u, max_perde)
    P = P[(P[:, 0] > 0) & (np.abs(P[:, 1]) <= max_perspektif)]
    puanlar = _toplu_puan(u, P, max_perde, tolerans)
    adaylar = [tuple(p) for p in P[np.argsort(-puanlar)[:iyilestirilecek]]]
    if onceki is not None:
        adaylar.append(tuple(onceki))

    en_iyi, en_iyi_puan = None, -np.inf
    for parametreler in adaylar:
        sonuc = _iyilestir(u, *parametreler, max_perde, tolerans, max_perspektif, min_eslesen)
        if sonuc is None:
            continue
        puan = _puan(u, *sonuc, max_perde, tolerans)
        if parametreler is adaylar[-1] and onceki is not None:
            puan += onceki_avantaji
        if puan > en_iyi_puan:
            en_iyi, en_iyi_puan = sonuc, puan
    if en_iyi is None:
        return None

    A, B, C = en_iyi
    numaralar, sapma = _esle(u, A, B, C, max_perde, tolerans)
    eslesen = numaralar > 0
    if eslesen.sum() < min_eslesen:
        return None

    # girişteki sıraya geri koy
    sonuc = np.full(len(u_hepsi), -1)
    sirali = np.flatnonzero(gecerli)[np.argsort(u_hepsi[gecerli], kind="stable")]
    sonuc[sirali] = numaralar
    return PerdeModeli(A=A, B=B, C=C, numaralar=sonuc, hata=float(sapma[eslesen].mean()))


# ------------------------------------------------------------ sap ile
def _eksen(sap: SapBolgesi):
    """(eşik ucunun ortası, gövde ucunun ortası)"""
    k = sap.koseler
    bas_orta, son_orta = (k[0] + k[3]) / 2, (k[1] + k[2]) / 2
    return (bas_orta, son_orta) if sap.esik_ucu == BAS else (son_orta, bas_orta)


def eksen_uzerinde(sap: SapBolgesi, noktalar) -> np.ndarray:
    """Noktaların sap ekseni boyunca eşiğe uzaklığı"""
    esik, govde = _eksen(sap)
    yon = (govde - esik) / max(np.linalg.norm(govde - esik), 1e-6)
    return (np.asarray(noktalar, dtype=np.float64).reshape(-1, 2) - esik) @ yon


def perde_cizgisi(sap: SapBolgesi, u: float) -> tuple[np.ndarray, np.ndarray]:
    """Eşikten u piksel uzaktaki perdenin üst ve alt ucu"""
    k = sap.koseler
    if sap.esik_ucu == BAS:
        ust_esik, ust_govde, alt_esik, alt_govde = k[0], k[1], k[3], k[2]
    else:
        ust_esik, ust_govde, alt_esik, alt_govde = k[1], k[0], k[2], k[3]
    esik, govde = _eksen(sap)
    t = u / max(np.linalg.norm(govde - esik), 1e-6)
    return ust_esik + t * (ust_govde - ust_esik), alt_esik + t * (alt_govde - alt_esik)


def sap_perdelerini_numarala(sap: SapBolgesi, **ayarlar) -> Optional[PerdeModeli]:
    if not sap.esik_bulundu or sap.esik_ucu is None or len(sap.perdeler) == 0:
        return None
    return perdeleri_numarala(eksen_uzerinde(sap, sap.perdeler), **ayarlar)


class PerdeTakipcisi:
    """Numaraları kareler arasında sabit tutar: önceki çözümü tercih eder,
    A/B/C'yi yumuşatır, birkaç kare bulamazsa sonuncuyu gösterir."""

    def __init__(self, alfa: float = 0.3, max_kayip_kare: int = 10, **ayarlar):
        self.alfa = alfa
        self.max_kayip_kare = max_kayip_kare
        self.ayarlar = ayarlar
        self.sifirla()

    def sifirla(self):
        self._model: Optional[PerdeModeli] = None
        self._kayip = 0

    def guncelle(self, sap: Optional[SapBolgesi]) -> Optional[PerdeModeli]:
        model = None
        if sap is not None and sap.esik_bulundu and sap.esik_ucu is not None and len(sap.perdeler):
            onceki = self._model.parametreler if self._model else None
            model = perdeleri_numarala(eksen_uzerinde(sap, sap.perdeler), onceki=onceki, **self.ayarlar)
        if model is None:
            self._kayip += 1
            if self._kayip > self.max_kayip_kare:
                self.sifirla()
            return self._model
        self._kayip = 0
        if self._model is not None:
            a = self.alfa
            model = replace(model, A=(1 - a) * self._model.A + a * model.A,
                            B=(1 - a) * self._model.B + a * model.B,
                            C=(1 - a) * self._model.C + a * model.C)
        self._model = model
        return model
