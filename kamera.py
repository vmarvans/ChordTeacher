"""
AŞAMA 1 - Kamera akışı
----------------------
Kameradan canlı görüntü alır, ekranda gösterir.

Tuşlar:
    q / ESC : çıkış
    s       : anlık görüntüyü 'kayitlar/' klasörüne kaydet
              (sonraki aşamalarda tel/perde tespitini fotoğraf üzerinde denemek için)
"""

import os
import time
from datetime import datetime

import cv2

# ---------------- Ayarlar ----------------
KAMERA_INDEX = 0          # Birden fazla kamera varsa 1, 2 ... dene
GENISLIK = 1280           # İnce teller için yüksek çözünürlük önemli
YUKSEKLIK = 720
PENCERE_ADI = "Gitar Akor - Asama 1: Kamera"
KAYIT_KLASORU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kayitlar")


def kamera_ac(index=KAMERA_INDEX, genislik=GENISLIK, yukseklik=YUKSEKLIK):
    """Kamerayı açar ve istenen çözünürlüğü ayarlamaya çalışır."""
    # Windows'ta CAP_DSHOW genelde daha hızlı açılır ve çözünürlük ayarını daha iyi uygular
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)  # varsayılan arka uçla tekrar dene
    if not cap.isOpened():
        raise RuntimeError(f"Kamera açılamadı (index={index}).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)

    gercek_g = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    gercek_y = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Kamera açıldı: {gercek_g}x{gercek_y}")
    return cap


def bilgi_yaz(kare, fps):
    """Ekranın sol üstüne FPS ve tuş bilgisini yazar."""
    metin = f"FPS: {fps:.1f}   [s] kaydet   [q] cikis"
    cv2.putText(kare, metin, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 0), 4, cv2.LINE_AA)          # siyah gölge (okunabilirlik)
    cv2.putText(kare, metin, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2, cv2.LINE_AA)


def kare_kaydet(kare):
    os.makedirs(KAYIT_KLASORU, exist_ok=True)
    ad = datetime.now().strftime("gitar_%Y%m%d_%H%M%S.png")
    yol = os.path.join(KAYIT_KLASORU, ad)
    cv2.imwrite(yol, kare)
    print(f"Kaydedildi: {yol}")


def main():
    cap = kamera_ac()
    onceki_zaman = time.time()
    fps = 0.0

    while True:
        ok, kare = cap.read()
        if not ok:
            print("Kare okunamadı, çıkılıyor.")
            break

        # FPS hesapla (yumuşatılmış)
        simdi = time.time()
        anlik = 1.0 / max(simdi - onceki_zaman, 1e-6)
        fps = 0.9 * fps + 0.1 * anlik if fps else anlik
        onceki_zaman = simdi

        gosterim = kare.copy()       # ham kareyi bozmamak için kopya üzerine çiz
        bilgi_yaz(gosterim, fps)
        cv2.imshow(PENCERE_ADI, gosterim)

        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord("q"), 27):
            break
        if tus == ord("s"):
            kare_kaydet(kare)        # yazısız ham kareyi kaydet

        # Pencere X ile kapatıldıysa çık
        if cv2.getWindowProperty(PENCERE_ADI, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
