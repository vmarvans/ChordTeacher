"""Ayarlar."""

import os
from dataclasses import dataclass

PROJE_KLASORU = os.path.dirname(os.path.abspath(__file__))
KAYIT_KLASORU = os.path.join(PROJE_KLASORU, "kayitlar")
CIKTI_KLASORU = os.path.join(PROJE_KLASORU, "ciktilar")


@dataclass(frozen=True)
class KameraAyarlari:
    index: int = 0             # başka kamera için 1, 2...
    genislik: int = 1280
    yukseklik: int = 720


@dataclass(frozen=True)
class SapTespitAyarlari:
    # sap açısı
    canny_alt: int = 50
    canny_ust: int = 150
    hough_esik: int = 80
    min_dogru_orani: float = 0.12     # kare genişliğine oranla en kısa doğru
    dogru_bosluk: int = 8
    max_sap_egimi: float = 45.0       # derece
    aci_toleransi: float = 3.0        # derece

    # kaba bant
    kume_boslugu_orani: float = 0.035
    min_kalinlik_orani: float = 0.05

    # perdeler
    serit_carpani: float = 2.5
    tophat_genislik: int = 9          # perde telinden geniş, aralıktan dar olmalı
    min_perde_sayisi: int = 4
    perde_boy_toleransi: float = 0.35

    duz_yukseklik: int = 120          # düz sap penceresinin yüksekliği
