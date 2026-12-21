"""
Sapın görüntüdeki yeri.

Köşe sırası: 0 bas_ust, 1 son_ust, 2 son_alt, 3 bas_alt.
"bas" ve "son" sadece eksenin yönü; eşiğin hangi uçta olduğunu esik_ucu söylüyor.
"""

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from cekirdek.geometri import homografi_hesapla, noktalari_donustur

BAS, SON = "bas", "son"


@dataclass(frozen=True)
class SapBolgesi:
    koseler: np.ndarray               # (4, 2) piksel
    aci: float                        # derece
    perde_sayisi: int = 0
    esik_ucu: Optional[str] = None    # BAS / SON
    esik_bulundu: bool = False        # kutunun ucu tam eşikte mi
    perdeler: Optional[np.ndarray] = None  # (N, 2) görülen perdelerin orta noktaları

    def __post_init__(self):
        koseler = np.asarray(self.koseler, dtype=np.float64)
        if koseler.shape != (4, 2):
            raise ValueError("SapBolgesi tam 4 köşe ister.")
        object.__setattr__(self, "koseler", koseler)
        perdeler = np.zeros((0, 2)) if self.perdeler is None else \
            np.asarray(self.perdeler, dtype=np.float64).reshape(-1, 2)
        object.__setattr__(self, "perdeler", perdeler)
        if self.esik_ucu not in (None, BAS, SON):
            raise ValueError("esik_ucu 'bas', 'son' ya da None olmalı.")

    @property
    def esik_kenari(self) -> Optional[np.ndarray]:
        """Eşik tarafındaki kenarın (üst, alt) köşeleri"""
        if self.esik_ucu == BAS:
            return self.koseler[[0, 3]]
        if self.esik_ucu == SON:
            return self.koseler[[1, 2]]
        return None

    @property
    def uzunluk(self) -> float:
        k = self.koseler
        return float((np.linalg.norm(k[1] - k[0]) + np.linalg.norm(k[2] - k[3])) / 2)

    @property
    def kalinlik(self) -> float:
        k = self.koseler
        return float((np.linalg.norm(k[3] - k[0]) + np.linalg.norm(k[2] - k[1])) / 2)

    def kalinlamasina_genislet(self, oran: float) -> "SapBolgesi":
        """Kutuyu yukarı ve aşağı biraz genişletir (sadece gösterim için)"""
        k = self.koseler.copy()
        for ust, alt in ((0, 3), (1, 2)):
            dikey = self.koseler[alt] - self.koseler[ust]
            k[ust] -= oran * dikey
            k[alt] += oran * dikey
        return replace(self, koseler=k)

    def duz_boyut(self, yukseklik: int) -> tuple[int, int]:
        """Düz sap görüntüsü için oranı koruyan (genişlik, yükseklik)"""
        genislik = max(1, round(yukseklik * self.uzunluk / max(self.kalinlik, 1e-6)))
        return genislik, yukseklik

    def duzlestirme_homografisi(self, genislik: int, yukseklik: int) -> np.ndarray:
        """Kamera -> düz dikdörtgen"""
        hedef = np.array([[0, 0], [genislik - 1, 0],
                          [genislik - 1, yukseklik - 1], [0, yukseklik - 1]], dtype=np.float64)
        return homografi_hesapla(self.koseler, hedef)

    def kameraya_tasi(self, duz_noktalar, genislik: int, yukseklik: int) -> np.ndarray:
        """Düz görüntüdeki noktaları kameraya geri taşır"""
        ters = np.linalg.inv(self.duzlestirme_homografisi(genislik, yukseklik))
        return noktalari_donustur(ters, duz_noktalar)
