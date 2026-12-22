"""Tellerin yeri ve klavyedeki bir noktanın görüntüdeki karşılığı."""

from collections import deque
from typing import Optional

import numpy as np

from cekirdek.perdeler import PerdeModeli, perde_cizgisi
from cekirdek.sap import SapBolgesi

# fotoğraflardan ölçülen değerler; ölçüm gelene kadar bunlar kullanılır
VARSAYILAN_TELLER = np.array([0.051, 0.227, 0.401, 0.576, 0.751, 0.926])


class TelTakipcisi:
    """Tel ölçümlerini biriktirip medyanını verir.

    Tellerin klavye kenarına göre yeri gitarın kendisine bağlı, kareden kareye
    değişmez. O yüzden çok sayıda ölçümün medyanı tek ölçümden çok daha sağlam.
    """

    def __init__(self, gecmis_boyu: int = 60):
        self._olcumler = deque(maxlen=gecmis_boyu)

    def guncelle(self, olcum: Optional[np.ndarray]) -> np.ndarray:
        if olcum is not None:
            self._olcumler.append(np.asarray(olcum, dtype=np.float64))
        return self.kesirler

    @property
    def kesirler(self) -> np.ndarray:
        """6 telin üst kenardan uzaklığı (0-1), üstteki kalın Mi"""
        if not self._olcumler:
            return VARSAYILAN_TELLER
        return np.median(np.array(self._olcumler), axis=0)


def klavye_noktasi(sap: SapBolgesi, u: float, tel_kesri: float) -> np.ndarray:
    """Eşikten u piksel uzakta, verilen tel üzerindeki noktanın görüntüdeki yeri"""
    ust, alt = perde_cizgisi(sap, u)
    return ust + tel_kesri * (alt - ust)


def basma_yeri(model: PerdeModeli, perde: int, oran: float = 0.65) -> float:
    """Parmağın basacağı yer: bir önceki perde ile bu perde arası, bu perdeye yakın"""
    onceki, bu = float(model.konum(perde - 1)), float(model.konum(perde))
    return onceki + oran * (bu - onceki)
