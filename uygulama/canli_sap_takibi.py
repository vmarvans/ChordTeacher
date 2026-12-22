"""
Canlı kamera döngüsü.

Tuşlar:
    q / ESC : çıkış
    s       : ham kareyi 'kayitlar/' klasörüne kaydet
    v       : video kaydını başlat/durdur (ham kareler, 'kayitlar/video_*.avi')
    d       : düzleştirilmiş sap penceresini aç/kapat
    1-9     : akor seç
    0       : akoru gizle
"""

import os
import time
from datetime import datetime
from typing import Optional

import cv2

from arayuz.cizim import KIRMIZI, YESIL, akor_ciz, perdeleri_ciz, sap_ciz, telleri_ciz, yazi_yaz
from cekirdek.akorlar import AKORLAR, Akor
from cekirdek.arayuzler import KareKaynagi, SapDedektoru
from cekirdek.perdeler import PerdeTakipcisi
from cekirdek.teller import TelTakipcisi
from cekirdek.yumusatma import SapYumusatici
from goruntu.duzlestirme import sapi_duzlestir
from goruntu.tel_tespiti import tel_kesirlerini_olc

ANA_PENCERE = "Gitar Akor - Sap Takibi"
DUZ_PENCERE = "Duzlestirilmis Sap"


class CanliSapTakibi:
    def __init__(self, kaynak: KareKaynagi, dedektor: SapDedektoru, kayit_klasoru: str,
                 yumusatici: Optional[SapYumusatici] = None,
                 perde_takipcisi: Optional[PerdeTakipcisi] = None,
                 tel_takipcisi: Optional[TelTakipcisi] = None,
                 akorlar: list[Akor] = AKORLAR, duz_yukseklik: int = 120):
        self.kaynak = kaynak
        self.dedektor = dedektor
        self.yumusatici = yumusatici
        self.perde_takipcisi = perde_takipcisi
        self.tel_takipcisi = tel_takipcisi or TelTakipcisi()
        self.akorlar = akorlar
        self.akor: Optional[Akor] = None
        self.kayit_klasoru = kayit_klasoru
        self.duz_yukseklik = duz_yukseklik
        self.duz_goster = True
        self._video: Optional[cv2.VideoWriter] = None
        self._fps = 0.0

    def calistir(self):
        fps, onceki = 0.0, time.time()
        while True:
            kare = self.kaynak.oku()
            if kare is None:
                print("Kare okunamadı, çıkılıyor.")
                break

            if self._video is not None:
                self._video.write(kare)      # ham kare, sonra araçla tekrar oynatmak için

            olcum = self.dedektor.bul(kare)
            sap = self.yumusatici.guncelle(olcum) if self.yumusatici else olcum
            perdeler = self.perde_takipcisi.guncelle(sap) if self.perde_takipcisi else None
            if olcum is not None and sap is not None:
                self.tel_takipcisi.guncelle(tel_kesirlerini_olc(kare, sap))

            simdi = time.time()
            anlik = 1.0 / max(simdi - onceki, 1e-6)
            fps = 0.9 * fps + 0.1 * anlik if fps else anlik
            onceki = simdi
            self._fps = fps

            gosterim = kare.copy()
            if sap is not None:
                sap_ciz(gosterim, sap)
                if perdeler is not None:
                    perdeleri_ciz(gosterim, sap, perdeler)
                    if self.akor is not None:
                        telleri_ciz(gosterim, sap, perdeler, self.tel_takipcisi.kesirler)
                        akor_ciz(gosterim, sap, perdeler, self.tel_takipcisi.kesirler, self.akor)
                esik = "esik: VAR" if sap.esik_bulundu else "esik: gorunmuyor"
                durum = f"Sap  aci={sap.aci:.1f}  perde={sap.perde_sayisi}  {esik}"
                if perdeler is not None:
                    durum += f"  numaralanan: {perdeler.eslesen_sayisi}"
                if olcum is None:
                    durum += "  (son konum)"
                yazi_yaz(gosterim, durum, (10, 60))
            else:
                yazi_yaz(gosterim, "Sap bulunamadi", (10, 60), KIRMIZI)
            yazi_yaz(gosterim, f"FPS: {fps:.1f}   [1-9] akor  [0] gizle  [s] kaydet  [v] video  [d] duz sap  [q] cikis")
            if self.akor is not None:
                yazi_yaz(gosterim, f"Akor: {self.akor.ad}", (gosterim.shape[1] - 260, 60), YESIL, 1.6)
            if self._video is not None:
                yazi_yaz(gosterim, "VIDEO KAYDEDILIYOR", (10, 90), KIRMIZI)
            cv2.imshow(ANA_PENCERE, gosterim)
            self._duz_pencereyi_guncelle(kare, sap)

            if not self._tus_isle(cv2.waitKey(1) & 0xFF, kare):
                break
            if cv2.getWindowProperty(ANA_PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                break   # X ile kapatıldı
        self._video_durdur()
        cv2.destroyAllWindows()

    def _duz_pencereyi_guncelle(self, kare, sap):
        if self.duz_goster and sap is not None:
            cv2.imshow(DUZ_PENCERE, sapi_duzlestir(kare, sap, self.duz_yukseklik))

    def _tus_isle(self, tus, kare) -> bool:
        """Çıkılacaksa False"""
        if tus in (ord("q"), 27):
            return False
        if tus == ord("s"):
            self._kare_kaydet(kare)
        if tus == ord("v"):
            if self._video is None:
                self._video_baslat(kare)
            else:
                self._video_durdur()
        if ord("1") <= tus <= ord("9") and tus - ord("1") < len(self.akorlar):
            self.akor = self.akorlar[tus - ord("1")]
        if tus == ord("0"):
            self.akor = None
        if tus == ord("d"):
            self.duz_goster = not self.duz_goster
            if not self.duz_goster:
                cv2.destroyWindow(DUZ_PENCERE)
        return True

    def _video_baslat(self, kare):
        os.makedirs(self.kayit_klasoru, exist_ok=True)
        yol = os.path.join(self.kayit_klasoru, datetime.now().strftime("video_%Y%m%d_%H%M%S.avi"))
        # ölçülen fps'i yaz ki video gerçek hızında oynasın
        fps = self._fps if 5 <= self._fps <= 60 else 30.0
        yukseklik, genislik = kare.shape[:2]
        self._video = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"MJPG"), fps, (genislik, yukseklik))
        if not self._video.isOpened():
            print(f"Video dosyası açılamadı: {yol}")
            self._video = None
            return
        self._video_yolu = yol
        print(f"Video kaydı başladı: {yol}")

    def _video_durdur(self):
        if self._video is not None:
            self._video.release()
            self._video = None
            print(f"Video kaydedildi: {self._video_yolu}")

    def _kare_kaydet(self, kare):
        os.makedirs(self.kayit_klasoru, exist_ok=True)
        yol = os.path.join(self.kayit_klasoru, datetime.now().strftime("gitar_%Y%m%d_%H%M%S.png"))
        cv2.imwrite(yol, kare)
        print(f"Kaydedildi: {yol}")
