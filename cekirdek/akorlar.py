"""Akor tablosu.

Teller kalın Mi'den ince mi'ye sıralı. perdeler: -1 çalınmaz, 0 boş tel,
n ise n. perdeye basılır. parmaklar: 1 işaret, 2 orta, 3 yüzük, 4 serçe.
"""

from dataclasses import dataclass

CALINMAZ = -1


@dataclass(frozen=True)
class Akor:
    ad: str
    perdeler: tuple[int, int, int, int, int, int]
    parmaklar: tuple[int, int, int, int, int, int]

    def __post_init__(self):
        if len(self.perdeler) != 6 or len(self.parmaklar) != 6:
            raise ValueError(f"{self.ad}: 6 tel olmalı")


AKORLAR = [
    Akor("C",  (-1, 3, 2, 0, 1, 0),  (0, 3, 2, 0, 1, 0)),
    Akor("D",  (-1, -1, 0, 2, 3, 2), (0, 0, 0, 1, 3, 2)),
    Akor("E",  (0, 2, 2, 1, 0, 0),   (0, 2, 3, 1, 0, 0)),
    Akor("G",  (3, 2, 0, 0, 0, 3),   (2, 1, 0, 0, 0, 3)),
    Akor("A",  (-1, 0, 2, 2, 2, 0),  (0, 0, 1, 2, 3, 0)),
    Akor("Am", (-1, 0, 2, 2, 1, 0),  (0, 0, 2, 3, 1, 0)),
    Akor("Em", (0, 2, 2, 0, 0, 0),   (0, 2, 3, 0, 0, 0)),
    Akor("Dm", (-1, -1, 0, 2, 3, 1), (0, 0, 0, 2, 3, 1)),
    Akor("F",  (1, 3, 3, 2, 1, 1),   (1, 3, 4, 2, 1, 1)),
]
