"""
Canlıda 'v' ile çekilen videoyu aynı işlemlerden tekrar geçirir (titreme vs. incelemek için).

    python -m araclar.videoda_sap_tespiti kayitlar/video_20261221_130414.avi
    python -m araclar.videoda_sap_tespiti kayitlar/video_20261221_130414.avi --akor G

Sonuçlar ciktilar/video/ içine: <ad>_sonuc.avi (solda ham, sağda yumuşatılmış)
ve <ad>_kayit.tsv (kare kare döküm).
"""

import argparse
import os

import cv2
import numpy as np

from arayuz.cizim import KIRMIZI, SARI, akor_ciz, perdeleri_ciz, sap_ciz, telleri_ciz, yazi_yaz
from ayarlar import CIKTI_KLASORU, SapTespitAyarlari
from cekirdek.akorlar import AKORLAR
from cekirdek.perdeler import PerdeTakipcisi
from cekirdek.teller import TelTakipcisi
from cekirdek.yumusatma import SapYumusatici
from goruntu.sap_tespiti import KlasikSapDedektoru
from goruntu.tel_tespiti import tel_kesirlerini_olc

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
    p.add_argument("--akor", help="sağ tarafa çizilecek akor, örn. G")
    arg = p.parse_args()
    akor = None
    if arg.akor:
        akor = next((a for a in AKORLAR if a.ad == arg.akor), None)
        if akor is None:
            raise SystemExit(f"Bilinmeyen akor: {arg.akor}  (olanlar: {', '.join(a.ad for a in AKORLAR)})")

    kaynak = cv2.VideoCapture(arg.video)
    if not kaynak.isOpened():
        raise SystemExit(f"Video açılamadı: {arg.video}")
    fps = kaynak.get(cv2.CAP_PROP_FPS) or 30.0
    os.makedirs(arg.cikti, exist_ok=True)
    ad = os.path.splitext(os.path.basename(arg.video))[0]

    dedektor = KlasikSapDedektoru(SapTespitAyarlari())
    yumusatici = SapYumusatici()
    perde_takipcisi = PerdeTakipcisi()
    tel_takipcisi = TelTakipcisi()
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
        if ham is not None and son is not None:
            tel_takipcisi.guncelle(tel_kesirlerini_olc(kare, son))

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
                    if akor is not None:
                        telleri_ciz(resim, sap, model, tel_takipcisi.kesirler)
                        akor_ciz(resim, sap, model, tel_takipcisi.kesirler, akor)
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
