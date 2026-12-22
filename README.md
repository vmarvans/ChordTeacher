# ChordTeacher – Gitar Akor

Webcam görüntüsünde gitar sapını, perdeleri ve telleri otomatik bulup seçilen akorun basılacak yerlerini canlı olarak sapın üstüne çizen bir program. Dijital görüntü işleme dersi için yapıldı. Derin öğrenme kullanılmıyor, her şey klasik görüntü işleme yöntemleriyle (OpenCV + NumPy) yapılıyor.

![G akoru](docs/ekran_goruntuleri/akor_G.jpg)

Elle köşe işaretlemek ya da işaretçi (marker) yapıştırmak gerekmiyor. Gitarı kameranın önünde tutman yeterli, sap her karede yeniden bulunuyor.

## Ekran görüntüleri

| C | Am |
|---|---|
| ![C akoru](docs/ekran_goruntuleri/akor_C.jpg) | ![Am akoru](docs/ekran_goruntuleri/akor_Am.jpg) |

Ekranda gördüklerin:

- **Mor dörtgen:** bulunan klavye (sap)
- **Kalın yeşil çizgi:** eşik (nut). Eşik görünmüyorsa o uç ince sarı çiziliyor.
- **Camgöbeği çizgiler ve numaralar:** görüntüde bulunan perdeler. Beyaz olanlar görünmeyen ama modelden hesaplanan perdeler.
- **Sarı yatay çizgiler:** 6 tel
- **Yeşil daireler:** basılacak yerler. İçindeki sayı parmak numarası (1 işaret, 2 orta, 3 yüzük, 4 serçe).
- **O / X:** eşiğin önündeki O boş çalınacak teli, X çalınmayacak teli gösteriyor.

## Kurulum

Python 3.10 veya üstü ve bir webcam gerekli.

```bash
git clone https://github.com/vmarvans/ChordTeacher.git
cd ChordTeacher
pip install -r requirements.txt
```

## Kullanım

```bash
python main.py
```

Gitarı sap yatay (±45° içinde) olacak şekilde kameraya göster. Sapın tamamının ya da en azından eşik tarafının kadrajda olması en iyisi. Sap bulununca mor kutu çıkıyor, perdeler numaralanınca akor seçebilirsin.

| Tuş | İşlev |
|---|---|
| `1` – `9` | Akor seç: 1 C, 2 D, 3 E, 4 G, 5 A, 6 Am, 7 Em, 8 Dm, 9 F |
| `0` | Akoru gizle |
| `d` | Düzleştirilmiş sap penceresini aç/kapat |
| `s` | O anki kareyi `kayitlar/` klasörüne PNG olarak kaydet |
| `v` | Video kaydını başlat/durdur (`kayitlar/video_*.avi`) |
| `q` / `ESC` | Çıkış |

Başka bir kamera kullanmak ya da çözünürlüğü değiştirmek için [ayarlar.py](ayarlar.py) içindeki `KameraAyarlari` değerlerini değiştir (`index`, `genislik`, `yukseklik`).

### Kayıtlar üzerinde deneme

Canlıda kaydedilen fotoğraf ve videolar kamera olmadan tekrar işlenebiliyor:

```bash
# kayitlar/ içindeki tüm fotoğraflar; sonuçlar ciktilar/sap_tespiti/ içine
python -m araclar.fotograflarda_sap_tespiti

# bir videoyu kare kare işler; sonuçlar ciktilar/video/ içine (.avi ve .tsv)
python -m araclar.videoda_sap_tespiti kayitlar/video_XXXX.avi --akor G
```

Video aracı solda ham tespiti, sağda yumuşatılmış sonucu yan yana gösteriyor. Titreme gibi zamana bağlı sorunlara bakmak için kullanışlı.

## Nasıl çalışıyor

Her kare için şu adımlar sırayla işleniyor:

### 1. Sap açısı ve kaba bant

Gri görüntüye Canny kenar bulma, sonra `HoughLinesP` uygulanıyor. Doğruların açıları uzunluklarına göre ağırlıklı bir histograma konuyor, en yüksek tepe sapın açısı oluyor. Bu açıdaki doğrular (sarı) kümeleniyor ve en büyük küme sapın kabaca nerede olduğunu veriyor.

![Kenarlar ve Hough doğruları](docs/ekran_goruntuleri/kenarlar_hough.jpg)

### 2. Perdeler ve klavyenin sınırları

Görüntü sap yatay olacak şekilde döndürülüyor. Top-hat ve Otsu eşikleme ile parlak, dikey perde telleri ayrılıyor. Parçalanmış perde telleri birleştiriliyor. Ardışık perde aralıklarının oranı yaklaşık 2^(-1/12) ≈ 0.944 olduğu için bu düzene uymayan adaylar (manyetik kenarları gibi) eleniyor. Perde uçlarının dış zarfı klavyenin üst ve alt kenarını, perdelerin dizilişi de uzunluğunu veriyor. Ötesi koyu ya da perdelerden belirgin parlak olan geniş blok eşik olarak işaretleniyor.

### 3. Perde numaralandırma

n. perdenin eşiğe uzaklığı `L · (1 − 2^(−n/12))`. Kamera sapa eğik baktığı için görüntüdeki konum perspektifle değişiyor:

```
u_n = (C + A·f_n) / (1 + B·f_n),     f_n = 1 − 2^(−n/12)
```

Burada A ölçek, B perspektif, C eşiğin kayması. Denklem A, B, C'ye göre doğrusal olduğu için en küçük kareler ile çözülüyor. Görülen ardışık 2–3 perdeye "bunlar n, n+1, …" diye numara verilip model çözülüyor, en çok perdeye uyan seçiliyor. Böylece eşik elin altında kalsa bile görünmeyen perdelerin yeri hesaplanabiliyor.

![Sap ve numaralı perdeler](docs/ekran_goruntuleri/sap_ve_perdeler.jpg)

### 4. Teller

Sap, 4 köşesinden hesaplanan homografi ile düz bir dikdörtgene çevriliyor (üstte). Dikey çekirdekli top-hat perdeleri ve noktaları silip yatay telleri bırakıyor (altta). Her satırın %75'lik değerinden bir profil çıkarılıyor ve buna eşit aralıklı 6 çizgilik bir tarak oturtuluyor. Tellerin klavyedeki yeri gitara bağlı olduğu ve kareden kareye değişmediği için son 60 ölçümün medyanı kullanılıyor.

![Düzleştirilmiş sap ve teller](docs/ekran_goruntuleri/duz_sap_ve_teller.jpg)

### 5. Titremeyi azaltma

- Sap köşelerine üstel ortalama uygulanıyor. Hareket büyükse ortalama daha hızlı takip ediyor.
- Tek karelik sıçramalar yok sayılıyor. Sap birkaç kare kaybolursa son konum gösteriliyor.
- Eşik elin altında kalınca görüntüdeki yeri hatırlanıyor. Gitar hareket ederse bu hafıza perdelerin kaymasına göre kaydırılıyor.
- Perde modelinin A, B, C değerlerine de üstel ortalama uygulanıyor.

### 6. Akor çizimi

Akor tablosunda her tel için basılacak perde ve parmak numarası var. Basma noktası, önceki perde ile basılacak perde arasında, basılacak perdeye daha yakın bir yere (aralığın %65'i) konuyor. Perde modeli ve tel konumları ile bu nokta kameradaki piksele çevrilip çiziliyor.

## Proje yapısı

Katmanlı bir yapı kullanıldı. `cekirdek/` OpenCV kullanmıyor. Uygulama dedektörü yalnızca bir arayüz üzerinden tanıyor, bu sayede klasik dedektör ileride bir CNN modeliyle değiştirilebilir.

```
main.py                 parçaları birleştirip canlı uygulamayı başlatır
ayarlar.py              kamera ve tespit ayarları
cekirdek/               saf mantık (sadece numpy)
  akorlar.py            akor tablosu
  arayuzler.py          SapDedektoru ve KareKaynagi arayüzleri
  geometri.py           homografi hesabı
  sap.py                sapın görüntüdeki yeri (SapBolgesi)
  perdeler.py           perde numaralandırma ve takip
  teller.py             tel takibi, klavye noktası -> piksel
  yumusatma.py          titreme önleme ve eşik hafızası
goruntu/                OpenCV ile görüntü işleme
  kamera.py             webcam
  sap_tespiti.py        klasik sap dedektörü
  duzlestirme.py        sapı düz görüntüye çevirme
  tel_tespiti.py        tel ölçümü
uygulama/
  canli_sap_takibi.py   kamera döngüsü ve tuşlar
arayuz/
  cizim.py              görüntü üstüne çizim
araclar/                kayıtlı fotoğraf ve videolarla deneme araçları
tests/                  birim testleri
```

## Testler

```bash
python -m unittest
```

## Sonuçlar ve sınırlar

Kayıtlı 32 fotoğrafın 31'inde sap bulunuyor. Eşiğin göründüğü 22 karede perdeler numaralanıyor, işaret noktalarıyla (3, 5, 7, 9, 12) gözle kontrol edildi. Canlıda kutu kararlı duruyor.

Bilinen sınırlar:

- Testler tek bir gitarla (SG tipi, koyu klavye) ve aynı odada yapıldı. Farklı gitar ve ışık koşulları pek denenmedi.
- Elle etiketlenmiş bir test seti yok, doğruluk gözle kontrol edildi.
- Sap kadrajda yatay olmalı (±45°).
- Akor tablosunda şimdilik sadece 9 açık akor var. Barre akorlar ve farklı pozisyonlar yok.
- Parmakların doğru yere basıp basmadığı kontrol edilmiyor.

## İleride yapılabilecekler

- Sap ve perdeler için CNN tabanlı bir keypoint modeli
- MediaPipe ile parmakların doğru yere basıp basmadığını kontrol etme
- Daha çok akor ve akor geçişi alıştırmaları
