"""
Gitar Akor. Çalıştırmak için: python main.py

Parçalar burada birleştiriliyor; dedektörü değiştirmek istersek sadece burası değişir.
"""

from ayarlar import KAYIT_KLASORU, KameraAyarlari, SapTespitAyarlari
from cekirdek.perdeler import PerdeTakipcisi
from cekirdek.teller import TelTakipcisi
from cekirdek.yumusatma import SapYumusatici
from goruntu.kamera import Kamera
from goruntu.sap_tespiti import KlasikSapDedektoru
from uygulama.canli_sap_takibi import CanliSapTakibi


def main():
    sap_ayarlari = SapTespitAyarlari()
    with Kamera(KameraAyarlari()) as kamera:
        print(f"Kamera açıldı: {kamera.genislik}x{kamera.yukseklik}")
        uygulama = CanliSapTakibi(
            kaynak=kamera,
            dedektor=KlasikSapDedektoru(sap_ayarlari),
            yumusatici=SapYumusatici(),
            perde_takipcisi=PerdeTakipcisi(),
            tel_takipcisi=TelTakipcisi(),
            kayit_klasoru=KAYIT_KLASORU,
            duz_yukseklik=sap_ayarlari.duz_yukseklik,
        )
        uygulama.calistir()


if __name__ == "__main__":
    main()
