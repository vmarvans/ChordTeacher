"""
Canlıda 'v' ile çekilen videoyu aynı işlemlerden tekrar geçirir (titreme vs. incelemek için).

    python -m araclar.videoda_sap_tespiti kayitlar/video_20261221_130414.avi

Sonuçlar ciktilar/video/ içine: <ad>_sonuc.avi (solda ham, sağda yumuşatılmış)
ve <ad>_kayit.tsv (kare kare döküm).
"""

import argparse
import os

import cv2
import numpy as np

from arayuz.cizim import KIRMIZI, SARI, perdeleri_ciz, sap_ciz, yazi_yaz
from ayarlar import CIKTI_KLASORU, SapTespitAyarlari
from cekirdek.perdeler import PerdeTakipcisi
from cekirdek.yumusatma import SapYumusatici
from goruntu.sap_tespiti import KlasikSapDedektoru

SUTUNLAR = ["kare", "ham_bulundu", "ham_esik", "ham_uzunluk", "son_esik", "son_uzunluk",
            "hafiza_yasi", "aci", "eslesen_perde", "perde1_u", "perde12_u", "perspektif"]


def esik_durumu(sap):
    if sap is None:
        return "-"
    return "VAR" if sap.esik_bulundu else ("yok" if sap.esik_ucu else "?")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--cikti", default=os.path.join(CIKTI_KLASORU, "video"))
    arg = p.parse_args()

    kaynak = cv2.VideoCapture(arg.video)
    if not kaynak.isOpened():
        raise SystemExit(f"Video açılamadı: {arg.video}")
    fps = kaynak.get(cv2.CAP_PROP_FPS) or 30.0
    os.makedirs(arg.cikti, exist_ok=True)
    ad = os.path.splitext(os.path.basename(arg.video))[0]

    dedektor = KlasikSapDedektoru(SapTespitAyarlari())
    yumusatici = SapYumusatici()
    perde_takipcisi = PerdeTakipcisi()
    yazici, satirlar = None, []
    ham_esikler, son_esikler, son_uzunluklar = [], [], []

    no = 0
    while True:
        ok, kare = kaynak.read()
        if not ok:
            break
        ham = dedektor.bul(kare)
        son = yumusatici.guncelle(ham)
        model = perde_takipcisi.guncelle(son)

        satirlar.append([no, int(ham is not None), esik_durumu(ham),
                         f"{ham.uzunluk:.1f}" if ham else "-", esik_durumu(son),
                         f"{son.uzunluk:.1f}" if son else "-",
                         (yumusatici.esik_hafizasi.yas if yumusatici.esik_hafizasi.dolu else -1), f"{ham.aci:.1f}" if ham else "-",
                         model.eslesen_sayisi if model else "-",
                         f"{model.konum(1):.1f}" if model else "-",
                         f"{model.konum(12):.1f}" if model else "-",
                         f"{model.B:.3f}" if model else "-"])
        ham_esikler.append(esik_durumu(ham))
        son_esikler.append(esik_durumu(son))
        son_uzunluklar.append(son.uzunluk if son else np.nan)

        sol, sag = kare.copy(), kare.copy()
        for resim, sap, baslik in ((sol, ham, "HAM"), (sag, son, "YUMUSATILMIS")):
            if sap is not None:
                sap_ciz(resim, sap)
                if resim is sag and model is not None:
                    perdeleri_ciz(resim, sap, model)
            yazi_yaz(resim, f"{baslik}  kare {no}  esik: {esik_durumu(sap)}", (10, 30),
                     SARI if sap is not None else KIRMIZI)
        panel = np.hstack([sol, sag])
        panel = cv2.resize(panel, (panel.shape[1] // 2, panel.shape[0] // 2))
        if yazici is None:
            yazici = cv2.VideoWriter(os.path.join(arg.cikti, ad + "_sonuc.avi"),
                                     cv2.VideoWriter_fourcc(*"MJPG"), fps, (panel.shape[1], panel.shape[0]))
        yazici.write(panel)
        no += 1

    kaynak.release()
    if yazici is not None:
        yazici.release()
    with open(os.path.join(arg.cikti, ad + "_kayit.tsv"), "w", encoding="utf-8") as f:
        f.write("\t".join(SUTUNLAR) + "\n")
        for s in satirlar:
            f.write("\t".join(map(str, s)) + "\n")

    def gecis_sayisi(durumlar):
        return sum(1 for a, b in zip(durumlar, durumlar[1:]) if a != b)

    uzunluk = np.array(son_uzunluklar)
    ardisik_fark = np.abs(np.diff(uzunluk))
    print(f"Kare sayısı            : {no}")
    print(f"Ham eşik durumu geçişi : {gecis_sayisi(ham_esikler)}  (VAR/yok arasında gidip gelme)")
    print(f"Son eşik durumu geçişi : {gecis_sayisi(son_esikler)}")
    if np.isfinite(ardisik_fark).any():
        print(f"Uzunluk kare-kare fark: medyan {np.nanmedian(ardisik_fark):.1f} px, "
              f"en büyük {np.nanmax(ardisik_fark):.1f} px")
    print(f"Çıktılar: {arg.cikti}")


if __name__ == "__main__":
    main()
