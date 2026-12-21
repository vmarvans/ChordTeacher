"""Sapı düz bir dikdörtgen görüntüye çevirir."""

import cv2
import numpy as np

from cekirdek.sap import SapBolgesi


def sapi_duzlestir(kare: np.ndarray, sap: SapBolgesi, yukseklik: int = 120,
                   kenar_payi: float = 0.12) -> np.ndarray:
    # kenardaki E telleri görünsün diye biraz pay bırakıyoruz
    if kenar_payi:
        sap = sap.kalinlamasina_genislet(kenar_payi)
    genislik, yukseklik = sap.duz_boyut(yukseklik)
    homografi = sap.duzlestirme_homografisi(genislik, yukseklik)
    return cv2.warpPerspective(kare, homografi, (genislik, yukseklik), flags=cv2.INTER_LINEAR)
