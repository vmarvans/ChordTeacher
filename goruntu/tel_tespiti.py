"""Tellerin klavyedeki yerini ölçer (düzleştirilmiş sap üzerinde)."""

from typing import Optional

import cv2
import numpy as np

from cekirdek.sap import SapBolgesi
from goruntu.duzlestirme import sapi_duzlestir

TEL_SAYISI = 6


def tel_kesirlerini_olc(kare: np.ndarray, sap: SapBolgesi, yukseklik: int = 160,
                        kenar_payi: float = 0.12, min_aralik: float = 0.15,
                        max_aralik: float = 0.20) -> Optional[np.ndarray]:
    """6 telin üst kenardan uzaklığı, klavye kalınlığına oranla (0 üst kenar, 1 alt kenar).

    Bulamazsa None.
    """
    duz = cv2.cvtColor(sapi_duzlestir(kare, sap, yukseklik, kenar_payi), cv2.COLOR_BGR2GRAY)
    # teller ince yatay parlak çizgi; dikey kernelli top-hat perdeleri ve noktaları siler
    tophat = cv2.morphologyEx(duz, cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
    # her satırın %75'liği: ince teller soluk, medyan onları siliyor
    profil = np.percentile(tophat, 75, axis=1)
    profil = np.convolve(profil, [0.25, 0.5, 0.25], mode="same")

    # piksel -> klavye kesri (kenar payı dahil)
    H = len(profil)
    olcek = H / (1 + 2 * kenar_payi)

    def kesir(y):
        return y / olcek - kenar_payi

    # eşit aralıklı 6 çizgi en çok hangi (ilk, aralık) ile oturuyor
    satirlar = np.arange(H)
    aralik = np.arange(min_aralik, max_aralik, 0.0025)[:, None, None] * olcek
    ilk = np.arange(0, H, 0.5)[None, :, None]
    y = ilk + aralik * np.arange(TEL_SAYISI)[None, None, :]
    puan = np.interp(y, satirlar, profil, left=-1e9, right=-1e9).sum(axis=2)
    # teller klavyenin dışında olamaz (kenardaki parlak çizgi tel sanılmasın)
    disarida = (kesir(y[..., 0]) < -0.03) | (kesir(y[..., -1]) > 1.03)
    puan[disarida] = -1e9
    i, j = np.unravel_index(np.argmax(puan), puan.shape)
    if puan[i, j] < -1e8:
        return None
    en_iyi = y[i, j]
    # en az 4 tel görünmüyorsa güvenme
    zemin = np.median(profil)
    tepeler = np.interp(en_iyi, satirlar, profil)
    if (tepeler > zemin + 1).sum() < 4 or np.sort(tepeler)[-3:].mean() < zemin + 5:
        return None
    return kesir(en_iyi)
