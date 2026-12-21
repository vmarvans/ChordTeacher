"""Görüntünün üstüne çizim."""

import cv2
import numpy as np

from cekirdek.perdeler import MAX_PERDE, PerdeModeli, eksen_uzerinde, perde_cizgisi
from cekirdek.sap import SapBolgesi

MOR = (255, 0, 255)
YESIL = (0, 255, 0)
SARI = (0, 255, 255)
KIRMIZI = (0, 0, 255)
SIYAH = (0, 0, 0)
BEYAZ = (255, 255, 255)
CAMGOBEGI = (255, 255, 0)


def yazi_yaz(kare, metin, konum=(10, 30), renk=YESIL, olcek=0.8):
    """Gölgeli yazı, her arka planda okunsun"""
    cv2.putText(kare, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, SIYAH, 4, cv2.LINE_AA)
    cv2.putText(kare, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, 2, cv2.LINE_AA)


def sap_ciz(kare: np.ndarray, sap: SapBolgesi, renk=MOR, kalinlik=2):
    """Sap kutusu. Eşik bulunduysa kalın yeşil, sadece tarafı belliyse ince sarı."""
    koseler = np.round(sap.koseler).astype(np.int32)
    cv2.polylines(kare, [koseler], True, renk, kalinlik, cv2.LINE_AA)
    kenar = sap.esik_kenari
    if kenar is not None:
        p1, p2 = (tuple(np.round(k).astype(int)) for k in kenar)
        if sap.esik_bulundu:
            cv2.line(kare, p1, p2, YESIL, kalinlik + 3, cv2.LINE_AA)
        else:
            cv2.line(kare, p1, p2, SARI, kalinlik, cv2.LINE_AA)



def perdeleri_ciz(kare: np.ndarray, sap: SapBolgesi, model: PerdeModeli, max_perde: int = MAX_PERDE):
    """Perdeleri numarasıyla çizer. Görülenler camgöbeği, hesaplananlar beyaz."""
    gorulen = set(int(n) for n in model.numaralar if n > 0)
    sap_boyu = float(np.max(eksen_uzerinde(sap, sap.koseler)))
    son_yazi = None
    for n in range(1, max_perde + 1):
        u = float(model.konum(n))
        if u > sap_boyu * 1.02:
            break
        ust, alt = perde_cizgisi(sap, u)
        p1, p2 = tuple(np.round(ust).astype(int)), tuple(np.round(alt).astype(int))
        if n in gorulen:
            cv2.line(kare, p1, p2, CAMGOBEGI, 2, cv2.LINE_AA)
        else:
            cv2.line(kare, p1, p2, BEYAZ, 1, cv2.LINE_AA)
        dikey = ust - alt
        yazi = ust + 0.35 * dikey
        metin = str(n)
        olcek = 0.5
        (gen, yuk), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olcek, 1)
        if son_yazi is not None and np.linalg.norm(yazi - son_yazi) < gen + 6:
            continue                     # numaralar üst üste binmesin
        son_yazi = yazi
        konum = (int(yazi[0] - gen / 2), int(yazi[1] + yuk / 2))
        yazi_yaz(kare, metin, konum, CAMGOBEGI if n in gorulen else BEYAZ, olcek)
