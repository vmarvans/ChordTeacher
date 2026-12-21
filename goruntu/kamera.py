"""Webcam'den kare okur."""

from typing import Optional

import cv2
import numpy as np

from ayarlar import KameraAyarlari


class Kamera:
    def __init__(self, ayarlar: KameraAyarlari = KameraAyarlari()):
        # Windows'ta DSHOW daha hızlı açılıyor
        self._cap = cv2.VideoCapture(ayarlar.index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(ayarlar.index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Kamera açılamadı (index={ayarlar.index}).")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, ayarlar.genislik)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ayarlar.yukseklik)
        self.genislik = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.yukseklik = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def oku(self) -> Optional[np.ndarray]:
        ok, kare = self._cap.read()
        return kare if ok else None

    def kapat(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.kapat()
