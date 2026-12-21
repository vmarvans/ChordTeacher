"""
Gitar sapını klasik görüntü işleme ile bulur.

1) Canny + HoughLinesP ile doğruları bul, en çok görülen açı sapın açısı.
2) Bu açıdaki doğruları kümele, en büyük küme sap (kaba merkez ve kalınlık).
3) Sapı yatay olacak şekilde döndür, top-hat + Otsu ile perde tellerini bul.
   Perde uçları klavyenin kenarlarını, perdelerin dizilişi uzunluğunu verir.
"""

from typing import Optional

import cv2
import numpy as np

from ayarlar import SapTespitAyarlari
from cekirdek.sap import BAS, SON, SapBolgesi


class KlasikSapDedektoru:
    def __init__(self, ayarlar: SapTespitAyarlari = SapTespitAyarlari()):
        self.ayarlar = ayarlar

    # ------------------------------------------------------------------ genel
    def bul(self, kare: np.ndarray) -> Optional[SapBolgesi]:
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)

        dogrular = self._dogrulari_bul(gri)
        if dogrular is None:
            return None

        aci, sap_dogrulari = self._sap_acisini_bul(dogrular)
        if aci is None:
            return None

        merkez, kaba_kalinlik = self._kaba_bandi_bul(sap_dogrulari, aci, gri.shape)
        return self._perdelerle_sinirla(gri, aci, merkez, kaba_kalinlik)

    # --------------------------------------------------------- 1) sap açısı
    def _dogrulari_bul(self, gri):
        a = self.ayarlar
        kenarlar = cv2.Canny(cv2.GaussianBlur(gri, (3, 3), 0), a.canny_alt, a.canny_ust)
        min_boy = int(gri.shape[1] * a.min_dogru_orani)
        dogrular = cv2.HoughLinesP(kenarlar, 1, np.pi / 180, a.hough_esik,
                                   minLineLength=min_boy, maxLineGap=a.dogru_bosluk)
        if dogrular is None:
            return None
        # OpenCV 4 (N,1,4), OpenCV 5 (N,4) döndürüyor
        return dogrular.reshape(-1, 4).astype(np.float64)

    def _sap_acisini_bul(self, dogrular):
        a = self.ayarlar
        dx = dogrular[:, 2] - dogrular[:, 0]
        dy = dogrular[:, 3] - dogrular[:, 1]
        acilar = (np.degrees(np.arctan2(dy, dx)) + 90) % 180 - 90   # [-90, 90)
        boylar = np.hypot(dx, dy)

        yatay = np.abs(acilar) < a.max_sap_egimi
        if not yatay.any():
            return None, None

        # uzunluğa göre ağırlıklı açı histogramı
        sinir = a.max_sap_egimi
        hist, _ = np.histogram(acilar[yatay], bins=int(2 * sinir), range=(-sinir, sinir),
                               weights=boylar[yatay])
        hist = np.convolve(hist, [1, 2, 1], mode="same")
        tepe = -sinir + np.argmax(hist) + 0.5

        secili = np.abs(acilar - tepe) < a.aci_toleransi
        aci = float(np.average(acilar[secili], weights=boylar[secili]))
        return aci, dogrular[secili]

    # ---------------------------------------------------------- 2) kaba bant
    def _kaba_bandi_bul(self, dogrular, aci, boyut):
        a = self.ayarlar
        yukseklik = boyut[0]
        t = np.radians(aci)
        c, s = np.cos(t), np.sin(t)

        # u: sap boyunca, v: sapa dik
        def uv(x, y):
            return x * c + y * s, -x * s + y * c

        u1, v1 = uv(dogrular[:, 0], dogrular[:, 1])
        u2, v2 = uv(dogrular[:, 2], dogrular[:, 3])
        v_orta = (v1 + v2) / 2
        boylar = np.abs(u2 - u1)

        # v'ye göre sırala, araya boşluk girince yeni küme
        sira = np.argsort(v_orta)
        bosluk = yukseklik * a.kume_boslugu_orani
        kumeler = [[sira[0]]]
        for i in sira[1:]:
            if v_orta[i] - v_orta[kumeler[-1][-1]] < bosluk:
                kumeler[-1].append(i)
            else:
                kumeler.append([i])
        en_iyi = np.array(max(kumeler, key=lambda k: boylar[k].sum()))

        v_merkez = float(np.average(v_orta[en_iyi], weights=boylar[en_iyi]))
        u_merkez = float(np.average(((u1 + u2) / 2)[en_iyi], weights=boylar[en_iyi]))
        kalinlik = float(v_orta[en_iyi].max() - v_orta[en_iyi].min())
        kalinlik = max(kalinlik, yukseklik * a.min_kalinlik_orani)

        merkez = (u_merkez * c - v_merkez * s, u_merkez * s + v_merkez * c)
        return merkez, kalinlik

    # ------------------------------------------------ 3) perdelerle sınırlar
    def _perdelerle_sinirla(self, gri, aci, merkez, kaba_kalinlik):
        a = self.ayarlar
        H, W = gri.shape

        # sapı yatay yapıp ortaya alan şerit
        serit_g = int(np.hypot(W, H))
        serit_y = int(2 * a.serit_carpani * kaba_kalinlik)
        M = cv2.getRotationMatrix2D(merkez, aci, 1.0)
        M[0, 2] += serit_g / 2 - merkez[0]
        M[1, 2] += serit_y / 2 - merkez[1]
        serit = cv2.warpAffine(gri, M, (serit_g, serit_y))

        ikili = self._perde_maskesi(serit, kaba_kalinlik)
        # görüntünün kenarı perde sanılmasın
        gecerli = cv2.warpAffine(np.full_like(gri, 255), M, (serit_g, serit_y))
        gecerli = cv2.erode(gecerli, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
        ikili = cv2.bitwise_and(ikili, gecerli)
        perdeler = self._perde_bilesenleri(serit, ikili, kaba_kalinlik)
        if perdeler is None:
            return None

        x, ust, alt = perdeler            # ust/alt: kenar doğruları (polyfit)
        x = np.sort(x)
        esik_ucu, esik_x = self._esigi_bul(serit, x, ust, alt)
        x0, x1 = float(x.min()), float(x.max())
        if esik_x is not None:
            # eşiğin ötesi headstock, oradaki adayları at
            yon = 1 if esik_ucu == SON else -1
            x = x[yon * x < yon * esik_x - 2]
            if len(x) < self.ayarlar.min_perde_sayisi:
                return None
            x0, x1 = (float(x.min()), esik_x) if yon > 0 else (esik_x, float(x.max()))

        serit_koseler = np.array([
            [x0, np.polyval(ust, x0)], [x1, np.polyval(ust, x1)],
            [x1, np.polyval(alt, x1)], [x0, np.polyval(alt, x0)],
        ])
        serit_perdeler = np.column_stack([x, (np.polyval(ust, x) + np.polyval(alt, x)) / 2])
        ters = cv2.invertAffineTransform(M)
        koseler = serit_koseler @ ters[:, :2].T + ters[:, 2]
        perde_noktalari = serit_perdeler @ ters[:, :2].T + ters[:, 2]
        return SapBolgesi(koseler=koseler, aci=aci, perde_sayisi=len(x),
                          esik_ucu=esik_ucu, esik_bulundu=esik_x is not None,
                          perdeler=perde_noktalari)

    # ------------------------------------------------------------ eşik (nut)
    @staticmethod
    def _esigi_bul(serit, x, ust, alt, min_oran=1.2, max_oran=4.5, koyulasma=0.8, cok_parlak=2.5):
        """Eşik hangi uçta, görünüyorsa şeritteki x'i ne? -> (esik_ucu, esik_x / None)

        Perde aralıkları eşiğe doğru büyür, taraf buradan belli. Eşik perde telinden
        biraz kalın parlak bir çizgi; ya ötesi (headstock) daha koyu ya da kendisi
        perdelerden çok daha parlak.
        """
        ara = np.diff(x)
        k = max(1, min(3, len(ara) // 3))
        yon = 1 if ara[-k:].mean() > ara[:k].mean() else -1
        esik_ucu = SON if yon > 0 else BAS
        son = x[-1] if yon > 0 else x[0]
        son_aralik = ara[-1] if yon > 0 else ara[0]

        # klavyenin orta kısmında sütun parlaklık profili
        y_ust, y_alt = np.polyval(ust, son), np.polyval(alt, son)
        pay = 0.2 * (y_alt - y_ust)
        profil = serit[max(0, int(y_ust + pay)):int(y_alt - pay)].astype(np.float64).mean(axis=0)
        profil = np.convolve(profil, np.ones(3) / 3, mode="same")
        yakin = x[-4:] if yon > 0 else x[:4]
        zemin = np.median(profil[int(yakin.min()):int(yakin.max())])

        def blok(c):
            """c civarındaki parlak çizgi: (tepe yeri, parlaklık, genişlik)"""
            c = int(round(c))
            lo, hi = max(0, c - 3), min(len(profil), c + 4)
            if lo >= hi:
                return c, zemin, 0
            p = lo + int(np.argmax(profil[lo:hi]))
            esik = (profil[p] + zemin) / 2
            sol = p
            while sol > 0 and profil[sol - 1] > esik:
                sol -= 1
            sag = p
            while sag < len(profil) - 1 and profil[sag + 1] > esik:
                sag += 1
            return p, profil[p], sag - sol + 1

        # normal bir perde teli ne kadar geniş ve parlak (5 perdenin medyanı)
        ornekler = [blok(c) for c in (x[-6:-1] if yon > 0 else x[1:6])]
        perde_gen = np.median([b[2] for b in ornekler])
        perde_parlak = np.median([b[1] for b in ornekler])

        def ortalama(a, b):
            a, b = sorted((int(a), int(b)))
            a, b = max(0, a), min(len(profil), b)
            return profil[a:b].mean() if b - a >= 3 else None

        def esik_mi(b):
            tepe, parlak, gen = b
            if not (min_oran * perde_gen <= gen <= max_oran * perde_gen):
                return False
            if parlak - zemin < 0.5 * (perde_parlak - zemin):
                return False
            # çok parlaksa ötesine bakmaya gerek yok (ters ışıkta ötesi koyu çıkmıyor)
            if parlak - zemin >= cok_parlak * max(perde_parlak - zemin, 1.0):
                return True
            # berisi klavye, ötesi headstock: ötesi daha koyu olmalı
            yari = gen / 2 + 2
            pencere = 0.6 * son_aralik
            berisi = ortalama(tepe - yon * yari, tepe - yon * (yari + pencere))
            otesi = ortalama(tepe + yon * yari, tepe + yon * (yari + pencere))
            return berisi is not None and otesi is not None and otesi < koyulasma * berisi

        # 1) son üç perdeden biri aslında eşik olabilir (dıştakinden başla)
        sirali = x[::-1] if yon > 0 else x
        for i in range(min(3, len(sirali) - 1)):
            b = blok(sirali[i])
            son_aralik = abs(sirali[i] - sirali[i + 1])
            if esik_mi(b):
                return esik_ucu, float(b[0])
        son_aralik = ara[-1] if yon > 0 else ara[0]

        # 2) yoksa biraz ileride ara
        bas_x = int(son + yon * 0.5 * son_aralik)
        bit_x = int(np.clip(son + yon * 2.3 * son_aralik, 0, len(profil) - 1))
        adim = 1 if yon > 0 else -1
        for c in range(bas_x, bit_x, adim):
            if 0 < c < len(profil) - 1 and profil[c] >= profil[c - 1] and profil[c] >= profil[c + 1]:
                b = blok(c)
                if esik_mi(b):
                    return esik_ucu, float(b[0])
        return esik_ucu, None

    def _perde_maskesi(self, serit, kaba_kalinlik):
        a = self.ayarlar
        yatay_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (a.tophat_genislik, 1))
        tophat = cv2.morphologyEx(serit, cv2.MORPH_TOPHAT, yatay_kernel)
        _, ikili = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # teller perde telini bölüyor, closing ile birleştir; opening ile kısa gürültüyü sil
        kopuk_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(kaba_kalinlik * 0.15))))
        ikili = cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, kopuk_kernel)
        dikey_boy = max(5, int(kaba_kalinlik * 0.3))
        dikey_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dikey_boy))
        return cv2.morphologyEx(ikili, cv2.MORPH_OPEN, dikey_kernel)

    def _perde_bilesenleri(self, serit, ikili, kaba_kalinlik):
        """Perde tellerini seçer -> (perde x'leri, üst kenar, alt kenar) ya da None"""
        a = self.ayarlar
        n, _, istat, _ = cv2.connectedComponentsWithStats(ikili, connectivity=8)
        if n <= 1:
            return None
        x, y, w, h = (istat[1:, i].astype(np.float64) for i in range(4))
        ince = (w <= np.maximum(4, h * 0.3))
        xm, y, w, h = self._parcalari_birlestir(x[ince] + w[ince] / 2, y[ince], w[ince], h[ince],
                                                bosluk=0.35 * kaba_kalinlik)

        uzun = h >= kaba_kalinlik * 0.4
        xm, y, w, h = xm[uzun], y[uzun], w[uzun], h[uzun]

        # perdenin iki yanı koyu klavye olmalı (manyetik kenarlarını eler)
        iki_yani_koyu = self._iki_yani_koyu(serit, xm, y, h, w)
        xm, y, h = xm[iki_yani_koyu], y[iki_yani_koyu], h[iki_yani_koyu]
        if len(xm) < a.min_perde_sayisi:
            return None

        # önce uzun ve aynı hizadaki adaylarla kaba kenarları bul
        uzunlar = h >= np.percentile(h, 50)
        orta = y + h / 2
        hizali = uzunlar & (np.abs(orta - np.median(orta[uzunlar])) <= 0.3 * np.median(h[uzunlar]))
        if hizali.sum() < 3:
            return None
        boy = float(np.median(h[hizali]))
        ust = self._dis_zarf(xm[hizali], y[hizali], iceri=+1, boy=boy)
        alt = self._dis_zarf(xm[hizali], (y + h)[hizali], iceri=-1, boy=boy)

        # bandın içinde ve yeterince uzun olanlar perde (ucu el/ışık yüzünden kısalabilir)
        bant = np.polyval(alt, xm) - np.polyval(ust, xm)
        pay = a.perde_boy_toleransi * bant
        secili = (y >= np.polyval(ust, xm) - pay) & (y + h <= np.polyval(alt, xm) + pay) & \
                 (h >= 0.45 * bant)
        if secili.sum() < a.min_perde_sayisi:
            return None

        # aralıkları düzenli giden diziyi al, gerisini (manyetik, headstock) at
        x_perde = self._duzenli_tarak(np.sort(xm[secili]))
        if x_perde is None or len(x_perde) < a.min_perde_sayisi:
            return None

        # kenarlar perde uçlarının dış zarfı (kısalan perdeler kenarı içeri çekmesin)
        gercek = np.isin(xm, x_perde)
        boy = float(np.median(h[gercek]))
        ust = self._dis_zarf(xm[gercek], y[gercek], iceri=+1, boy=boy)
        alt = self._dis_zarf(xm[gercek], (y + h)[gercek], iceri=-1, boy=boy)
        return x_perde, ust, alt

    @staticmethod
    def _parcalari_birlestir(xm, y, w, h, bosluk, x_tolerans=3.0):
        """Aynı x'teki kopuk parçaları tek perde yapar -> (x, üst y, genişlik, boy)"""
        sira = np.lexsort((y, xm))
        gruplar = []                        # [x toplamı, adet, üst, alt, genişlik]
        for i in sira:
            ust_i, alt_i = y[i], y[i] + h[i]
            for g in gruplar[-4:]:
                gx = g[0] / g[1]
                if abs(xm[i] - gx) <= x_tolerans and ust_i - g[3] <= bosluk and g[2] - alt_i <= bosluk:
                    g[0] += xm[i]; g[1] += 1
                    g[2], g[3], g[4] = min(g[2], ust_i), max(g[3], alt_i), max(g[4], w[i])
                    break
            else:
                gruplar.append([xm[i], 1, ust_i, alt_i, w[i]])
        if not gruplar:
            bos = np.zeros(0)
            return bos, bos, bos, bos
        g = np.array(gruplar)
        return g[:, 0] / g[:, 1], g[:, 2], g[:, 4], g[:, 3] - g[:, 2]

    @staticmethod
    def _dis_zarf(x, y, iceri, boy, ic_tolerans=0.06, dis_tolerans=0.2, min_oran=0.4):
        """Noktaların dış kenarına doğru uydurur. iceri: üst kenar için +1, alt için -1.

        Her turda fazla içeride kalanları (kısalmış perdeler) ve çok dışarı
        taşanları atıp tekrar uydurur.
        """
        ic, dis = max(2.0, ic_tolerans * boy), dis_tolerans * boy
        en_az = max(3, int(np.ceil(min_oran * len(x))))
        tut = np.ones(len(x), dtype=bool)
        for _ in range(6):
            dogru = np.polyfit(x[tut], y[tut], 1)
            r = iceri * (y - np.polyval(dogru, x))          # > 0 ise içeride
            yeni = (r <= ic) & (r >= -dis)
            if yeni.sum() < en_az:
                # çok az kaldı, en dıştakileri al
                aday = np.where(r >= -dis)[0]
                if len(aday) < en_az:
                    break
                yeni = np.zeros(len(x), dtype=bool)
                yeni[aday[np.argsort(r[aday])[:en_az]]] = True
            if np.array_equal(yeni, tut):
                break
            tut = yeni
        return np.polyfit(x[tut], y[tut], 1)

    @staticmethod
    def _duzenli_tarak(x, bakilacak_aday=4, max_kapali=8, tolerans=0.2):
        """Aralıkları düzenli değişen en uzun perde dizisini bulur.

        Komşu aralıklar hep aynı oranla değişir (~1.06). El k perdeyi kapatırsa
        boşluk birim * (r + r^2 + ... + r^k) olur. Arada kalan sahte adaylar atlanır.
        """
        # aynı x iki kez gelirse sıfır aralık olmasın
        x = np.unique(x)
        n = len(x)
        if n < 4:
            return None
        kuvvetler = np.arange(1, max_kapali + 1)

        def kapali_sayisi(gercek, birim, r):
            """Boşluk kaç perde aralığına denk geliyor? Uymuyorsa None."""
            bilinmiyor = r is None          # ilk adımda oran belli değil
            r = 1.0 if bilinmiyor else r
            beklenen = birim * np.cumsum(r ** kuvvetler)
            # hata √k ile büyüsün, yoksa her büyük boşluk bir şeye uyar
            hata = np.abs(gercek - beklenen) / (birim * np.sqrt(kuvvetler))
            if bilinmiyor or r < 0.98:
                # gövdeye doğru atlama yok, yoksa manyetik kenarları perde sanılıyor
                hata[1:] = np.inf
            k = int(np.argmin(hata))
            return (k + 1, beklenen[k]) if hata[k] <= tolerans else (None, None)

        def yuru(i, j, yon):
            """x[i] -> x[j] aralığından başlayıp yon yönünde perde toplar -> (indeksler, atlanan)"""
            secilen, atlanan = [j], 0
            birim, r = abs(x[j] - x[i]), None
            while True:
                son = secilen[-1]
                for aday in range(son + yon, son + yon * (bakilacak_aday + 1), yon):
                    if not 0 <= aday < n:
                        break
                    bosluk = abs(x[aday] - x[son])
                    k, beklenen = kapali_sayisi(bosluk, birim, r)
                    if k:
                        r = 1.0 if r is None else r
                        yeni_birim = birim * r ** k * bosluk / beklenen
                        r = float(np.clip((yeni_birim / birim) ** (1 / k), 0.85, 1.2))
                        birim = yeni_birim
                        secilen.append(aday)
                        atlanan += k - 1
                        break
                if secilen[-1] == son:
                    return secilen, atlanan

        en_iyi, en_iyi_puan = [], -np.inf
        for i in range(n - 1):
            # x[i] -> x[i+1]'den iki yöne yürü
            sag, atlanan_sag = yuru(i, i + 1, +1)
            sol, atlanan_sol = yuru(i + 1, i, -1)
            dizi = sorted(set(sol) | set(sag))
            # çok atlayan dizi şüpheli (yarım aralıklı sahte diziler)
            puan = len(dizi) - 0.5 * (atlanan_sag + atlanan_sol)
            if puan > en_iyi_puan:
                en_iyi, en_iyi_puan = dizi, puan
        return x[en_iyi] if len(en_iyi) >= 4 else None

    @staticmethod
    def _iki_yani_koyu(serit, xm, y, h, w):
        """Adayın sağı ve solu klavye kadar koyu mu?"""
        # zemini şeridin ortasından al, kenarlarda kıyafet/duvar olabilir
        orta = serit.shape[0] // 2
        cekirdek = serit[max(0, orta - serit.shape[0] // 8):orta + serit.shape[0] // 8]
        zemin = np.median(cekirdek[cekirdek > 0]) if np.any(cekirdek > 0) else 0
        sinir = zemin * 1.6 + 15
        sonuc = np.zeros(len(xm), dtype=bool)
        for i, (xc, yy, hh, ww) in enumerate(zip(xm, y, h, w)):
            y0, y1 = int(yy + hh * 0.2), int(yy + hh * 0.8)
            pay = int(ww / 2) + 3
            sol = serit[y0:y1, max(0, int(xc) - pay - 5):max(0, int(xc) - pay)]
            sag = serit[y0:y1, int(xc) + pay:int(xc) + pay + 5]
            if sol.size == 0 or sag.size == 0:
                continue
            sonuc[i] = np.median(sol) < sinir and np.median(sag) < sinir
        return sonuc
