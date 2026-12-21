"""Homografi hesapları (sadece numpy)."""

import numpy as np


def homografi_hesapla(kaynak, hedef):
    """4 nokta çiftinden 3x3 homografi (DLT)"""
    kaynak = np.asarray(kaynak, dtype=np.float64)
    hedef = np.asarray(hedef, dtype=np.float64)
    if kaynak.shape != (4, 2) or hedef.shape != (4, 2):
        raise ValueError("Homografi için tam 4 nokta çifti gerekir.")

    # h33 = 1, her nokta 2 denklem -> 8 denklem 8 bilinmeyen
    A, b = [], []
    for (x, y), (u, v) in zip(kaynak, hedef):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.array(A), np.array(b))
    return np.append(h, 1.0).reshape(3, 3)


def noktalari_donustur(homografi, noktalar):
    noktalar = np.asarray(noktalar, dtype=np.float64).reshape(-1, 2)
    homojen = np.hstack([noktalar, np.ones((len(noktalar), 1))])
    sonuc = homojen @ np.asarray(homografi).T
    return sonuc[:, :2] / sonuc[:, 2:3]
