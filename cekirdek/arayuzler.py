"""
Uygulama sadece bunları biliyor. İleride CNN'li bir dedektör yazarsak
aynı bul() metodunu vermesi yeterli.
"""

from typing import Optional, Protocol

import numpy as np

from cekirdek.sap import SapBolgesi


class SapDedektoru(Protocol):
    def bul(self, kare: np.ndarray) -> Optional[SapBolgesi]:
        """Bulamazsa None"""
        ...


class KareKaynagi(Protocol):
    def oku(self) -> Optional[np.ndarray]:
        """Bittiyse None"""
        ...
