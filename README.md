# YMH219-ImageClassifier: ML.NET ile Görüntü Sınıflandırma

Seçilen bir görüntünün hangi kategoriye ait olduğunu tahmin eden masaüstü uygulaması. Model **ML.NET** ile
**kodla eğitilir** (çok sınıflı lojistik regresyon, L-BFGS Maximum Entropy), `model.zip` olarak kaydedilir ve
uygulama içinden çağrılarak (`PredictionEngine.Predict`) tahmin edilen etiket ile güven skoru gösterilir.

Örnek veri seti üç kategorilidir: **daire**, **kare**, **üçgen**.

> **Not (Avalonia):** Föyde Windows Forms ve PictureBox istenmektedir. Geliştirme macOS (Apple Silicon) üzerinde
> yapıldığı için hocanın onayıyla Windows Forms yerine aynı olay tabanlı modeli kullanan, çapraz platform
> **Avalonia UI** tercih edildi. PictureBox'ın yerini Avalonia `Image` kontrolü alır.
>
> **Not (Model Builder):** ML.NET Model Builder yalnızca Windows'taki Visual Studio'da çalıştığı için föyün izin
> verdiği ikinci yol seçildi: model **kodla** eğitilir. Model Builder'ın görüntü sınıflandırmada kullandığı
> TensorFlow tabanlı `Microsoft.ML.Vision` paketi Apple Silicon'ı desteklemediğinden, görüntüler önce kendi yazdığımız
> ön işleme adımıyla sayısal bir özellik vektörüne çevrilir, ML.NET eğitmeni bu vektörler üzerinde eğitilir.

## Kullanılan Teknolojiler / NuGet Paketleri

| Paket | Sürüm | Kullanım |
|---|---|---|
| .NET 8 / C# 12 | — | Uygulama çatısı |
| Avalonia UI (`Avalonia`, `.Desktop`, `.Themes.Fluent`, `.Fonts.Inter`) | 11.2.3 | Arayüz |
| `Microsoft.ML` | 4.0.3 | Veri yükleme, dönüştürücüler, `LbfgsMaximumEntropy` eğitmeni, değerlendirme, model kaydet/yükle, `PredictionEngine` |
| SkiaSharp (Avalonia ile birlikte gelir) | 2.88 | Görüntü dosyasını çözme ve küçültme |

Kullanılan ML.NET bileşenleri: `MLContext`, `Data.LoadFromEnumerable`, `Data.TrainTestSplit`,
`Transforms.Conversion.MapValueToKey` / `MapKeyToValue`, `MulticlassClassification.Trainers.LbfgsMaximumEntropy`,
`MulticlassClassification.Evaluate`, `Model.Save` / `Model.Load`, `Model.CreatePredictionEngine`.

## Veri Seti ve Eğitim Ortamı

| | |
|---|---|
| Veri seti | Geometrik şekiller: `dataset/train` (3 × 80 = 240 görüntü), `dataset/test` (3 × 15 = 45 görüntü) |
| Kategori sayısı | 3 (daire, kare, ucgen) |
| Görüntü | 128×128 PNG; şeklin rengi, boyutu, konumu ve dönüş açısı, arka plan tonu (açık/koyu) rastgele, üstüne bulanıklık ve gürültü eklenmiş |
| Kaynak | `tools/generate_dataset.py` ile üretildi (Python + Pillow, sabit tohum `219`: her çalıştırmada aynı veri seti çıkar) |
| Eğitim ortamı | MacBook Air, Apple Silicon (arm64), yalnızca **CPU**; eğitim birkaç saniye sürer |

`dataset/test` klasöründeki görüntüler eğitimde **kullanılmaz**; modeli daha önce görmediği görüntülerle denemek
içindir.

Uygulama başka bir veri setiyle de eğitilebilir: her kategori için resimler içeren ayrı bir alt klasör yeterlidir
(klasör adı = etiket), ör. `kediler/`, `kopekler/`.

## Proje Yapısı

```
YMH219-ImageClassifier.sln
dataset/
├── train/{daire,kare,ucgen}/*.png   # eğitim verisi
└── test/{daire,kare,ucgen}/*.png    # eğitimde kullanılmayan deneme görüntüleri
tools/generate_dataset.py            # veri setini üreten betik
src/ImageClassifier/
├── Models/
│   ├── ImageData.cs                 # ML.NET giriş (Label, Features[256]) ve çıkış (PredictedLabel, Score[]) sınıfları
│   └── PredictionResult.cs          # Tahmin sonucu, sınıf olasılığı, eğitim raporu
├── Services/
│   ├── ImageFeatureExtractor.cs     # Görüntü → 256 sayılık özellik vektörü
│   ├── ImageClassifierService.cs    # Eğitim, doğrulama, kaydet/yükle, Predict
│   ├── CsvExporter.cs               # Toplu tahmin sonuçlarını CSV'ye çevirir
│   ├── AppPaths.cs                  # Dosya konumları
│   └── ClassifierException.cs       # Kullanıcıya gösterilebilir hata
└── Views/MainWindow                 # Arayüz
```

### Nasıl çalışır?

1. **Ön işleme (`ImageFeatureExtractor`):** Görüntü 64×64'e küçültülüp gri tonlamaya çevrilir. Kenar piksellerinin
   ortancası arka plan tonu kabul edilir ve her pikselin bu tondan farkı alınır; böylece nesne, arka plan açık da
   koyu da olsa öne çıkar. Belirgin piksellerin sınır kutusuna kırpılır (konum ve boyut etkisiz hale gelir), bölge
   16×16 ızgaraya örneklenip 0–1 aralığına ölçeklenir → **256 sayılık özellik vektörü**.
2. **Eğitim (`ImageClassifierService.Train`):** Klasör adları etiket olarak okunur. İşlem hattı:
   `MapValueToKey(Label)` → `LbfgsMaximumEntropy` → `MapKeyToValue(PredictedLabel)`.
   Önce verinin %20'si ayrılıp kalanla eğitilen model bu kısımda ölçülür (doğruluk, log-loss);
   ardından son model tüm veriyle eğitilir ve kaydedilir.
3. **Tahmin (`Predict`):** Seçilen görüntü aynı ön işlemden geçirilir, `PredictionEngine` tahmin edilen etiketi ve her
   sınıf için olasılığı (`Score`) döner. Sınıf adları, `Score` sütununun `SlotNames` notundan okunur.
4. Model `~/Library/Application Support/YMH219-ImageClassifier/model.zip` (Windows'ta
   `%LOCALAPPDATA%\YMH219-ImageClassifier\model.zip`) dosyasına kaydedilir ve uygulama açılırken otomatik yüklenir.

## Kurulum ve Çalıştırma

Gereksinim: [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0)

```bash
git clone https://github.com/nevayildiz/YMH219-ImageClassifier.git
cd YMH219-ImageClassifier
dotnet run --project src/ImageClassifier
```

Rider / Visual Studio ile `YMH219-ImageClassifier.sln` açılıp **ImageClassifier** projesi çalıştırılır.

**İlk kullanım:**
1. Uygulama repodaki `dataset/train` klasörünü kendisi bulur (sağdaki **Model ve Eğitim** kartında görünür).
   Başka bir veri seti için **Veri Seti Seç**.
2. **Modeli Eğit** → kategoriler, görüntü sayıları ve doğrulama doğruluğu gösterilir; model kaydedilir.
3. **Görüntü Seç** ile `dataset/test` içinden (veya kendi çizdiğiniz) bir görüntü seçin → tahmin, güven skoru ve
   tüm sınıfların olasılıkları görünür.
4. **Klasörü Tahmin Et** ile `dataset/test` klasörünün tamamını sınıflandırın; **Sonuçları Kaydet (CSV)** ile
   kaydedin.

Veri setini yeniden üretmek için (isteğe bağlı): `python3 tools/generate_dataset.py` (Pillow gerekir).

## Temel Özellikler

**Asgari gereksinimler**
- ✅ En az iki kategorili etiketli veri setiyle kodla model eğitimi (3 kategori, 240 görüntü)
- ✅ Kullanıcı görüntü seçer, uygulama tahmin edilen kategoriyi gösterir
- ✅ Seçilen görüntü arayüzde gösterilir
- ✅ Tahmin edilen etiket ve güven skoru (olasılık) gösterilir; güven %60'ın altındaysa uyarı verilir
- ✅ Hata yönetimi: bulunamayan / resim olmayan / tek renk dosya, eksik veya bozuk model dosyası, kategori sayısı
  yetersiz veri seti, kaydedilemeyen model. Uygulama kapanmadan anlaşılır mesaj gösterir.

**İsteğe bağlı geliştirmeler**
- ✅ Üç kategori
- ✅ Tüm sınıfların güven skorlarını listeleme (olasılık çubukları)
- ✅ Bir klasördeki tüm görüntüleri toplu tahmin etme (alt klasör adı kategoriyse doğru/yanlış ve doğruluk yüzdesi)
- ✅ Tahmin sonuçlarını dosyaya kaydetme (CSV, Excel uyumlu)
- ➕ Eğitim sonrası doğrulama raporu (doğruluk, log-loss), başka veri seti seçme, kayıtlı model dosyası açma

## Ekran Görüntüleri

**Tahmin**: eğitimde kullanılmayan bir test görüntüsü (`dataset/test/daire`) için tahmin edilen etiket, güven skoru
ve tüm sınıfların olasılıkları. Sağ üstte eğitim raporu (240 görüntü, doğrulama doğruluğu %100) görülüyor.

![Tahmin](docs/screenshots/tahmin.png)

**Toplu tahmin**: `dataset/test` klasöründeki 45 görüntünün tamamı doğru sınıflandırıldı (45/45). Listeden seçilen
`kare_015.png` görüntüsü ve olasılıkları gösteriliyor.

![Toplu tahmin](docs/screenshots/toplu-tahmin.png)

**Hata bildirimi**: içinde nesne olmayan tek renk bir resim seçildiğinde tahmin yapılmaz, uygulama kapanmadan
anlaşılır bir mesaj gösterir. (Resim olmayan bir dosyada da "resim olarak açılamadı" mesajı çıkar.)

![Hata mesajı](docs/screenshots/hata-mesaji.png)

## Bilinen Sınırlamalar / Geliştirme Notları

- Ön işleme, düz bir arka plan üzerindeki **tek bir nesne** varsayımına dayanır (kenar pikselleri arka plan kabul
  edilir). Karmaşık arka planlı fotoğraflarda (ör. kedi/köpek) doğruluk düşük olur; bu tür veriler için önceden
  eğitilmiş bir derin ağdan (ResNet vb., ONNX) özellik çıkarmak gerekir.
- Model **kapalı küme** sınıflandırıcıdır: eğitimde olmayan bir şey (ör. yıldız) gösterilse de bilinen sınıflardan
  birini seçer. Böyle durumlarda güven skoru genellikle düşer ve arayüz uyarı verir.
- Veri seti sentetiktir (programla üretilmiştir). Bu nedenle doğruluk gerçek fotoğraflı veri setlerine göre yüksek çıkar.
- Model Builder ve `Microsoft.ML.Vision` (TensorFlow) Apple Silicon'da kullanılamadığı için transfer öğrenme yapılmadı.

---

**Öğrenci:** Neva Yıldız · **Numara:** 250541034 · Nesne Tabanlı Programlama (YMH 219)
