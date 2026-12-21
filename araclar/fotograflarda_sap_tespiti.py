"""
Kayıtlı fotoğraflarda sap tespitini dener.

    python -m araclar.fotograflarda_sap_tespiti
    python -m araclar.fotograflarda_sap_tespiti --desen "gitar_20261221_*.png"

Sonuçlar ciktilar/sap_tespiti/ içine: ozet.jpg, duz_saplar.jpg ve her foto ayrı.
"""

import argparse
import glob
import os
import time

import cv2
import numpy as np

from arayuz.cizim import SARI, perdeleri_ciz, sap_ciz, yazi_yaz
from ayarlar import CIKTI_KLASORU, KAYIT_KLASORU, SapTespitAyarlari
from cekirdek.perdeler import sap_perdelerini_numarala
from goruntu.duzlestirme import sapi_duzlestir
from goruntu.sap_tespiti import KlasikSapDedektoru

ONIZLEME = (480, 270)
SUTUN = 4
DUZ_GENISLIK = 900


def izgara(goruntuler, sutun):
    bos = np.zeros_like(goruntuler[0])
    goruntuler = goruntuler + [bos] * (-len(goruntuler) % sutun)
    satirlar = [np.hstack(goruntuler[i:i + sutun]) for i in range(0, len(goruntuler), sutun)]
    return np.vstack(satirlar)


def duz_serit(duz, no):
    """Düz sapı alt alta dizmek için sabit genişliğe getirir"""
    if duz.shape[1] > DUZ_GENISLIK:
        oran = DUZ_GENISLIK / duz.shape[1]
        duz = cv2.resize(duz, (DUZ_GENISLIK, max(1, round(duz.shape[0] * oran))))
    duz = cv2.copyMakeBorder(duz, 0, 4, 0, DUZ_GENISLIK - duz.shape[1], cv2.BORDER_CONSTANT)
    yazi_yaz(duz, str(no), (5, 25), SARI, 0.7)
    return duz


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--klasor", default=KAYIT_KLASORU)
    p.add_argument("--desen", default="*.png")
    p.add_argument("--cikti", default=os.path.join(CIKTI_KLASORU, "sap_tespiti"))
    arg = p.parse_args()

    yollar = sorted(glob.glob(os.path.join(arg.klasor, arg.desen)))
    if not yollar:
        raise SystemExit(f"Fotoğraf bulunamadı: {os.path.join(arg.klasor, arg.desen)}")
    os.makedirs(arg.cikti, exist_ok=True)

    ayarlar = SapTespitAyarlari()
    dedektor = KlasikSapDedektoru(ayarlar)
    onizlemeler, duzler, sureler, bulunan = [], [], [], 0

    for no, yol in enumerate(yollar):
        kare = cv2.imread(yol)
        bas = time.perf_counter()
        sap = dedektor.bul(kare)
        sureler.append((time.perf_counter() - bas) * 1000)

        cizili = kare.copy()
        if sap is not None:
            bulunan += 1
            sap_ciz(cizili, sap, kalinlik=3)
            esik = "esik VAR" if sap.esik_bulundu else "esik yok"
            durum = f"{no}  aci={sap.aci:.1f}  perde={sap.perde_sayisi}  {esik}"
            model = sap_perdelerini_numarala(sap)
            if model is not None:
                perdeleri_ciz(cizili, sap, model)
                durum += f"  numara: {model.eslesen_sayisi}/{len(sap.perdeler)} B={model.B:+.2f} hata={model.hata:.2f}"
            duzler.append(duz_serit(sapi_duzlestir(kare, sap, ayarlar.duz_yukseklik), no))
        else:
            durum = f"{no}  BULUNAMADI"
        yazi_yaz(cizili, durum, (10, 45), SARI, 1.2)

        ad = os.path.splitext(os.path.basename(yol))[0]
        cv2.imwrite(os.path.join(arg.cikti, ad + ".jpg"), cizili)
        onizlemeler.append(cv2.resize(cizili, ONIZLEME))
        print(f"[{no:2d}] {ad}: {durum}  ({sureler[-1]:.0f} ms)")

    cv2.imwrite(os.path.join(arg.cikti, "ozet.jpg"), izgara(onizlemeler, SUTUN))
    if duzler:
        cv2.imwrite(os.path.join(arg.cikti, "duz_saplar.jpg"), np.vstack(duzler))
    print(f"\nBulunan: {bulunan}/{len(yollar)}   ortalama süre: {np.mean(sureler):.0f} ms")
    print(f"Çıktılar: {arg.cikti}")


if __name__ == "__main__":
    main()
