"""Görüntünün üstüne çizim."""

import cv2
import numpy as np

from cekirdek.akorlar import CALINMAZ, Akor
from cekirdek.perdeler import MAX_PERDE, PerdeModeli, eksen_uzerinde, perde_cizgisi
from cekirdek.sap import SapBolgesi
from cekirdek.teller import basma_yeri, klavye_noktasi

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


def _nokta(p):
    return tuple(np.round(p).astype(int))


def telleri_ciz(kare: np.ndarray, sap: SapBolgesi, model: PerdeModeli, teller: np.ndarray):
    """Telleri eşikten gövde ucuna kadar ince çizer"""
    bas = float(model.konum(0))
    son = float(np.max(eksen_uzerinde(sap, sap.koseler)))
    for t in teller:
        cv2.line(kare, _nokta(klavye_noktasi(sap, bas, t)), _nokta(klavye_noktasi(sap, son, t)),
                 SARI, 1, cv2.LINE_AA)


def akor_ciz(kare: np.ndarray, sap: SapBolgesi, model: PerdeModeli, teller: np.ndarray, akor: Akor):
    """Basılacak yerlere parmak numaralı nokta, boş tele O, çalınmayan tele X"""
    aralik = float(np.mean(np.diff(teller))) * sap.kalinlik
    r = max(4, int(0.45 * aralik))
    ilk_perde = float(model.konum(1) - model.konum(0))
    esik_onu = float(model.konum(0)) - 0.5 * ilk_perde      # eşiğin hemen dışı
    for tel, (perde, parmak) in enumerate(zip(akor.perdeler, akor.parmaklar)):
        t = teller[tel]
        if perde == CALINMAZ:
            p = klavye_noktasi(sap, esik_onu, t)
            d = int(r * 0.7)
            cv2.line(kare, _nokta(p - d), _nokta(p + d), KIRMIZI, 2, cv2.LINE_AA)
            cv2.line(kare, _nokta(p + [d, -d]), _nokta(p + [-d, d]), KIRMIZI, 2, cv2.LINE_AA)
        elif perde == 0:
            cv2.circle(kare, _nokta(klavye_noktasi(sap, esik_onu, t)), int(r * 0.8), YESIL, 2, cv2.LINE_AA)
        else:
            p = _nokta(klavye_noktasi(sap, basma_yeri(model, perde), t))
            cv2.circle(kare, p, r, YESIL, -1, cv2.LINE_AA)
            cv2.circle(kare, p, r, SIYAH, 1, cv2.LINE_AA)
            if parmak:
                metin = str(parmak)
                olcek = max(0.35, r / 22)
                (gen, yuk), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olcek, 2)
                cv2.putText(kare, metin, (p[0] - gen // 2, p[1] + yuk // 2), cv2.FONT_HERSHEY_SIMPLEX,
                            olcek, SIYAH, 2, cv2.LINE_AA)
