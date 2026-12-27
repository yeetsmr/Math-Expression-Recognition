# Handwritten Math Reader

Tek satır el yazısı aritmetik ifadeleri fotoğraftan okuyan İngilizce arayüzlü bir Streamlit uygulaması. Proje, önceden eğitilmiş 16 sınıflı CNN ve HOG + doğrusal SVM modellerini içerir. Desteklenen işaretler 0–9, +, −, ×, ÷, ( ve ) şeklindedir.

## Windows ve VS Code

1. ZIP'in tamamını bir klasöre çıkar. Klasördeki **BASLAT.bat** dosyasına çift tıkla. Bilgisayarda 64 bit Python 3.12–3.14 bulunmalı. İlk açılış internet bağlantısıyla proje klasöründe .venv oluşturur ve bağımlılıkları kurar.
2. Tarayıcıda **Grid paper** örneğini kontrol et. Beklenen okuma `12+3×4`, sonuç `24`. Pencere otomatik açılmazsa terminalde görünen yerel adresi aç. Uygulama çalışırken terminal açık kalmalı. Durdurmak için Ctrl+C kullan.
3. **Upload photo** bölümünden bir JPG veya PNG seç. İfadeyi tek satır yaz. Perspektif düzeltmesini gözlemek için dört köşe de kadrajda olsun. Mavi tükenmez kalemle kareli kâğıtta **Blue ink** seçimi çizgileri bastırmaya yardımcı olur.
4. Kutularla iki modelin ilk tahminlerini karşılaştır. **Recognized expression** alanında düzeltme yapıp Enter'a basabilirsin. **Image processing steps** bölümünde üç eşiği yan yana görebilir, maskeleri ve 28×28 sembolleri indirebilirsin.

Kodları incelemek için VS Code'da bu klasörü aç. Python yorumlayıcısı olarak `.venv\Scripts\python.exe` seç. Başlatıcıya alternatif olarak proje dizinindeki PowerShell terminalinde şu komutları kullanabilirsin.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Linux ve macOS için `python3 -m venv .venv`, ardından `source .venv/bin/activate`, `python -m pip install -r requirements.txt` ve `python main.py` çalıştır. Aşağıdaki komutlarda python etkin sanal ortamın yorumlayıcısıdır. PowerShell'de etkinleştirmeden çalıştırmak için python yerine `.\.venv\Scripts\python.exe` yaz.

### Terminalden tek fotoğraf

```text
python main.py examples/kareli.jpg --method otsu --ink auto --out cikti
```

Her iki modelin okumasını ve sonucunu yazdırır. Düzeltilmiş sayfa, aydınlatma, maske ve kutu görüntülerini kaydeder. Yöntemler `otsu`, `gaussian`, `sauvola`. Mürekkep seçenekleri `auto`, `blue`, `dark`.

## Gerçek fotoğraflarla ölçüm

Fotoğrafları aynı klasöre koy ve aşağıdaki biçimde bir `fotograflar/manifest.csv` dosyası hazırla. Her görüntüye karşılık gelen ifadeyi ve çekim koşulunu gir. İki modelin karşılaştırması terminalden `evaluate.py` ile çalışır. Uygulama yüklediğin fotoğrafları bu klasöre kaydetmez.

```csv
file,expression,condition
foto01.jpg,12+3×4,clean
foto02.jpg,(18-6)÷3,shadow
```

Dosya yolları CSV'nin bulunduğu dizine göredir. Her satırda tek fotoğraf ve gerçek etiket bulunur. Önerilen koşullar normal çekim (clean), gölge (shadow), bulanıklık (blur), dönme (rotation), gürültü (noise). Aynı ifadelerin farklı koşullardaki çekimlerini eşleştir. Farklı yazarlardan örnekler topla ve nihai test fotoğraflarını eşik ayarı ya da eğitim için kullanma.

```text
python evaluate.py fotograflar/manifest.csv --out fotograf_sonuclari
python evaluate.py benchmark/manifest.csv --out benchmark_results --augment --synthetic
python -m unittest discover -s tests
```

`--augment` sadece clean satırları için ayrıca dört yapay varyant üretir. Mevcut bozuk çekimler kendi koşullarında kalır. Aynı temel resimden üretilen varyantları bağımsız çekimler olarak sayma. `--synthetic` sentetik girdileri raporda işaretler.

Her deneyin report.html sayfası tarayıcıda çevrimdışı açılır. summary.csv koşula göre ölçümleri, predictions.csv her tahmini, confusion.csv sıfırdan büyük matris hücrelerini içerir. Boş tahminler de ölçüme dahildir. Sembol doğruluğu Levenshtein hizalamasında doğru eşleşme sayısının doğru, yanlış, eksik ve fazla sembollerin toplamına oranıdır. CER, ekleme + silme + değiştirme sayısının gerçek uzunluğa oranıdır. Tam ifade doğruluğu, eşdeğer işlem karakterleri standartlaştırıldıktan sonra tüm sembolleri doğru tahmin edilen satırların oranıdır. Sonucun tesadüfen doğru hesaplanması yeterli sayılmaz.

## Paketle birlikte gelen deney sonuçları

**Tekil semboller.** Testte sınıflandırıcıya önceden ayrılmış 15.053 sembol verildi. Aynı 16 sınıfın toplu doğruluğu örneklerin sayısına göre ağırlıklıdır. Matrislerde satır gerçek, sütun tahmin edilen sınıftır. Dosyalar models/metrics.json, models/cnn_confusion.csv ve models/svm_confusion.csv içindedir.

| Kaynak | Adet | CNN | HOG + SVM |
|---|---:|---:|---:|
| MNIST test | 10.000 | %98,74 | %96,95 |
| HASYv2 fold 1 test, seçili sınıflar | 312 | %98,40 | %95,51 |
| CROHME 2013 yerel ayırma | 4.741 | %97,76 | %96,60 |
| Toplam | 15.053 | %98,43 | %96,81 |

**Uçtan uca deney.** benchmark/ altındaki 60 sentetik işlem satırı, ayrılan HASYv2 ve CROHME sembollerinden oluşturuldu. Her satırın normal görüntüsü ile dört varyantı, toplam 300 görüntü ve 1.800 model-yöntem tahmini vardır. Aşağıdaki yüzdeler beş koşulun tamamını kapsar. Bu ölçümler gerçek kamera çekimlerindeki performansı belirlemez.

| Eşikleme | CNN sembol | CNN tam ifade | SVM sembol | SVM tam ifade |
|---|---:|---:|---:|---:|
| Otsu | %95,61 | 237/300 (%79,00) | %94,81 | 222/300 (%74,00) |
| Adaptif Gauss | %95,51 | 236/300 (%78,67) | %94,03 | 219/300 (%73,00) |
| Sauvola | %95,34 | 232/300 (%77,33) | %94,34 | 217/300 (%72,33) |

| Otsu ile tam ifade | Normal | Gölge | Bulanıklık | Dönme | Gürültü |
|---|---:|---:|---:|---:|---:|
| CNN | 48/60 | 48/60 | 47/60 | 46/60 | 48/60 |
| HOG + SVM | 43/60 | 44/60 | 44/60 | 46/60 | 45/60 |

Örneğin bazı 9'lar 3 olarak okundu. Aynı şekil beş varyantta da bulunduğu için tek bir zor yazı birden fazla hataya yol açabilir. Ayrıntılar **benchmark_results/report.html** içinde. examples/ altındaki 12 ayrı geliştirme örneğinde MNIST test rakamları ve programla çizilen işlem işaretleri kullanıldı. Bu örnekler segmentasyon ayarları sırasında görüldü ve yukarıdaki 60 satıra dahil edilmedi.

## Nasıl çalışıyor?

- **vision.py** Canny kenarlarından büyük, dışbükey, içi çevresinden aydınlık bir dörtgen arar. Dört köşe bulunursa homografi uygular. Kısmi sayfada görünen alanı kullanır. Arka planı morfolojik kapama ve yumuşatmayla tahmin edip görüntüyü bu tahmine böler. Mavi mürekkep için renk kanallarından, koyu mürekkep için ızgaranın parlaklığından yararlanır.
- **İkilileştirme ve segmentasyon** global Otsu, adaptif Gauss veya Sauvola (k = 0,20, R = 128) kullanır. Satır eğimi, bağlı bileşenlerin merkezlerinden kestirilir. Küçük boşluklar kapatılır, bölme işaretinin noktaları çizgiyle birleştirilir. Yeterince geniş bileşenlerde düşey piksel toplamının derin bir minimumu varsa kesme denenir. Kutular soldan sağa sıralanır, uzun kenar 20 piksele getirilir, şekil 28×28 alanda ortalanır.
- **recognition.py** OpenCV ile ONNX ağırlıklarını ve NumPy ile doğrusal SVM katsayılarını açar. 7×7 hücre, 14×14 blok, 7 piksel adım ve 9 yön kullanan HOG tanımlayıcısı 324 özellik üretir. Her model bağımsız tahmin verir.
- **arithmetic.py** parantezleri, tekli işaretleri, çarpma ve bölmeyi, ardından toplama ve çıkarmayı işler. Tam kesirlerle hesaplar. Sıfıra bölme ve sözdizimi hataları arayüzde gösterilir. Çok basamaklı tam sayılar desteklenir. Ondalıklar, kesir çizgileri, üsler, örtük çarpma ve çok satırlı işlemler kapsam dışıdır.
- **Sınırlar** yoğun gölgeler, mürekkeple benzer koyuluktaki kareler, kadraj dışında kalan işaretler, üst üste binen semboller ve belirgin bir ayırma noktası bulunmayan bitişik yazı hataya yol açabilir. Gerekirse fotoğrafı yalnızca işlem satırı kalacak şekilde kırp.

## Eğitimi yeniden üretme

**Colab** için Egitim.ipynb dosyasını Google Colab'a yükle. İlk hücrede proje ZIP'ini seç. Hücreler veri indirmeyi, eğitimi, ONNX aktarımını ve deneyi çalıştırır. Model ağırlıklarını ve deney çıktısını tek ZIP olarak indirir. Notebook, paketin içindeki Python betiklerini kullanır.

Yerel eğitim için Python 3.12 ile test edilmiş komutlar aşağıdadır. İlk eğitim MNIST, HASYv2 ve CROHME arşivlerini data/ klasörüne indirir ve SHA-256 özetlerini doğrular. Ağ erişimi gerekiyorsa kaynak adresleri dataset.py içinde bulunur. Kurulu paketle günlük tanıma için veri arşivleri gerekmez.

```text
python -m pip install -r requirements-train.txt
python train.py --data data --epochs 7 --per-class 3000 --seed 42
python make_examples.py --data data
python benchmark.py --data data
python evaluate.py benchmark/manifest.csv --out benchmark_results --augment --synthetic
```

Eğitimde test ayrımı artırmadan önce yapılır. MNIST'in resmî ayrımı ve HASYv2 fold 1 kullanılır. CROHME 2013 arşivinde test şekillerinin sembol etiketleri bulunmadığı için etiketli eğitim ifadelerinin dosya adı SHA-256 değeri mod 10 ile bir bölüm ayrılır. Kalan 0 ise tüm ifadenin sembolleri yerel test grubuna girer. Aynı ifadenin sembolleri ayrılmaz. Bu ayrım yazar bağımsızlığı garantisi vermez. İki bozuk InkML kaydı ayrıştırılamadığı için atlandı. Bu sonuçlar resmî CROHME yarışma skorlarıyla karşılaştırılamaz.

Her sınıf için 3.000 örnek seçilerek toplam 48.000 örneklik ortak eğitim dizisi hazırlanır. Az örnekli sınıflar dönme, kaydırma, ölçek, eğim ve kalınlık değişiklikleriyle tamamlanır. LinearSVC için C = 0,3 kullanılır. CNN, 12/24/40 kanallı 3×3 evrişimler, iki havuzlama, 80 birimlik tam bağlı katman, %25 dropout ve 16 çıkıştan oluşur. AdamW ile 7 tur eğitilir. PyTorch 2.8 CPU, scikit-learn 1.8 ve OpenCV 4.14 ile üretilmiş ağırlıklar pakettedir. GPU ve kitaplık sürümlerine göre yeniden eğitimde küçük farklar görülebilir.

## Kaynaklar ve veri koşulları

- R. C. Gonzalez ve R. E. Woods, *Digital Image Processing*, Pearson.
- N. Otsu, “A Threshold Selection Method from Gray-Level Histograms”, 1979. https://doi.org/10.1109/TSMC.1979.4310076
- J. Sauvola ve M. Pietikäinen, “Adaptive Document Image Binarization”, 2000. https://doi.org/10.1016/S0031-3203(99)00055-2
- N. Dalal ve B. Triggs, “Histograms of Oriented Gradients for Human Detection”, 2005. https://doi.org/10.1109/CVPR.2005.177
- Y. LeCun vd., “Gradient-Based Learning Applied to Document Recognition”, 1998. https://doi.org/10.1109/5.726791
- MNIST, Y. LeCun, C. Cortes ve C. Burges. https://keras.io/api/datasets/mnist/
- M. Thoma, “The HASYv2 Dataset”, 2017. https://arxiv.org/abs/1701.08380 • https://doi.org/10.5281/zenodo.259444 • https://www.kaggle.com/datasets/guru001/hasyv2
- CROHME, MathBrush, HAMEX, MfrDB, ExpressMatch ve KAIST. Kullanılan R. Tatman veri derlemesi ve CROHME kaynaklı türetilmiş örnekler için CC BY-NC-SA 4.0 koşulları geçerlidir. InkML çizgileri kırpılmış, ölçeklenmiş ve sentetik sayfalara yerleştirilmiştir. https://www.kaggle.com/datasets/rtatman/handwritten-mathematical-expressions • https://creativecommons.org/licenses/by-nc-sa/4.0/
- OpenCV ve scikit-learn başvuru belgeleri. https://docs.opencv.org/4.x/ • https://scikit-learn.org/stable/

## CENG471 raporundaki ek deneyler

Proje ZIP'ini çıkarınca terminali MatematikOCR klasöründe aç. Hazır ağırlıklarla ve temel bağımlılıklarla şu komutlar çalışır. İlk iki komut, aynı adlı sonuç dosyalarını güncellediği için denemeyi bir kopyada çalıştırabilirsin.

~~~text
python evaluate.py benchmark/manifest.csv --out benchmark_results --augment --synthetic
python study.py
python profile_pipeline.py --out timing.csv
~~~

- study.py, sınıf ölçümlerini class_metrics.csv dosyasına, gölge deneyini ablation.csv dosyasına ve 60 temel ifade üzerinden 10.000 tekrarlı eşleştirilmiş bootstrap sonucunu study.json dosyasına yazar. Üç dosya da benchmark_results klasöründedir.
- profile_pipeline.py, 60 normal görüntüde üç tekrar yapar. JPEG çözme ve tarayıcı süresi kapsam dışındadır. Donanım farklılıkları sonuçları etkiler.
- Veri denetimi için eğitim bağımlılıklarını kur ve `python audit_data.py --data data --out audit_data.json` çalıştır. Bu adım, orijinal arşivleri indirir ve eğitim örneklerini aynı tohumla yeniden oluşturur. Çakışma denetimi, yazar dağılımı ve sekiz birebir görüntü eşleşmesinin etkisi audit_data.json içinde kayıtlıdır.
- Egitim.ipynb açıldığında proje klasörünü içeren CENG471_Proje.zip dosyasını seçebilirsin. Defter alt klasörlerde train.py dosyasını arar.

Uygulama, model eğitimi, deneyler, görseller ve belgeler OpenAI Codex desteğiyle hazırlanmıştır. Veri kaynakları, kullanım şartları, sunum ve öğrenci katkıları için raporun 9. bölümüne ve eklerine bak.
