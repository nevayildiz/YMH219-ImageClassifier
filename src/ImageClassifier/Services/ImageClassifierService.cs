using System.Diagnostics;
using ImageClassifier.Models;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace ImageClassifier.Services;

/// <summary>
/// ML.NET modelinin eğitilmesi, kaydedilmesi, yüklenmesi ve tahmin (Predict) için kullanılması.
///
/// Veri seti düzeni: her kategori için bir alt klasör, klasör adı = etiket.
/// <code>
/// dataset/train/daire/*.png
/// dataset/train/kare/*.png
/// dataset/train/ucgen/*.png
/// </code>
/// </summary>
public sealed class ImageClassifierService : IDisposable
{
    private const int MinImagesPerLabel = 3;
    private const string SlotNamesKind = "SlotNames";

    private readonly MLContext _ml = new(seed: 219);
    private readonly object _engineLock = new(); // PredictionEngine iş parçacığı güvenli değildir.
    private PredictionEngine<ImageData, ImagePrediction>? _engine;
    private string[] _labels = Array.Empty<string>();

    public bool IsReady => _engine is not null;

    /// <summary>Modelin bildiği kategoriler (olasılık dizisiyle aynı sırada).</summary>
    public IReadOnlyList<string> Labels => _labels;

    // =====================================================================
    // Eğitim
    // =====================================================================

    /// <summary>
    /// Klasördeki etiketli görüntülerle modeli eğitir, doğrular ve <see cref="AppPaths.ModelFile"/>'a kaydeder.
    /// Uzun sürebileceği için arka plan iş parçacığında çağrılmalıdır.
    /// </summary>
    public TrainingReport Train(string datasetFolder, IProgress<string>? progress = null)
    {
        var stopwatch = Stopwatch.StartNew();
        var files = ScanDataset(datasetFolder);

        // 1. Görüntüleri özellik vektörlerine çevir; okunamayan dosyaları atla.
        var samples = new List<ImageData>();
        var counts = files.Keys.ToDictionary(label => label, _ => 0);
        var skipped = 0;
        var total = files.Values.Sum(list => list.Count);
        var done = 0;

        foreach (var (label, paths) in files)
        {
            foreach (var path in paths)
            {
                try
                {
                    samples.Add(new ImageData { Label = label, Features = ImageFeatureExtractor.Extract(path) });
                    counts[label]++;
                }
                catch (ClassifierException)
                {
                    skipped++;
                }

                if (++done % 20 == 0 || done == total)
                    progress?.Report($"Görüntüler işleniyor... {done}/{total}");
            }
        }

        var tooFew = counts.Where(pair => pair.Value < MinImagesPerLabel).Select(pair => pair.Key).ToList();
        if (tooFew.Count > 0)
            throw new ClassifierException(
                $"Şu kategorilerde okunabilen en az {MinImagesPerLabel} görüntü yok: {string.Join(", ", tooFew)}");

        var data = _ml.Data.LoadFromEnumerable(samples);

        // 2. İşlem hattı: metin etiket → anahtar, çok sınıflı lojistik regresyon (L-BFGS), anahtar → metin.
        var trainingPipeline = _ml.Transforms.Conversion.MapValueToKey(nameof(ImageData.Label))
            .Append(_ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy(
                labelColumnName: nameof(ImageData.Label),
                featureColumnName: nameof(ImageData.Features)));
        var fullPipeline = trainingPipeline
            .Append(_ml.Transforms.Conversion.MapKeyToValue(nameof(ImagePrediction.PredictedLabel)));

        // 3. Doğrulama: verinin %20'si ayrılır, kalanla eğitilen model bu kısımda ölçülür.
        progress?.Report("Doğrulama için eğitiliyor...");
        var split = _ml.Data.TrainTestSplit(data, testFraction: 0.2, seed: 219);
        var validationCount = _ml.Data.CreateEnumerable<ImageData>(split.TestSet, reuseRowObject: true).Count();
        double accuracy = double.NaN, logLoss = double.NaN;
        if (validationCount > 0)
        {
            var validationModel = trainingPipeline.Fit(split.TrainSet);
            var metrics = _ml.MulticlassClassification.Evaluate(
                validationModel.Transform(split.TestSet), labelColumnName: nameof(ImageData.Label));
            accuracy = metrics.MicroAccuracy;
            logLoss = metrics.LogLoss;
        }

        // 4. Son model tüm veriyle eğitilir ve kaydedilir.
        progress?.Report("Son model tüm veriyle eğitiliyor...");
        var model = fullPipeline.Fit(data);

        try
        {
            Directory.CreateDirectory(AppPaths.Root);
            _ml.Model.Save(model, data.Schema, AppPaths.ModelFile);
        }
        catch (Exception ex)
        {
            throw new ClassifierException($"Model kaydedilemedi: {ex.Message}", ex);
        }

        UseModel(model);
        stopwatch.Stop();
        return new TrainingReport(counts, skipped, accuracy, logLoss, validationCount, stopwatch.Elapsed);
    }

    /// <summary>Veri seti klasöründeki kategori klasörlerini ve görüntü dosyalarını listeler.</summary>
    public static SortedDictionary<string, List<string>> ScanDataset(string folder)
    {
        if (!Directory.Exists(folder))
            throw new ClassifierException($"Veri seti klasörü bulunamadı: {folder}");

        var result = new SortedDictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
        foreach (var dir in Directory.GetDirectories(folder))
        {
            var images = Directory.GetFiles(dir).Where(AppPaths.IsImageFile).OrderBy(f => f).ToList();
            if (images.Count > 0)
                result[Path.GetFileName(dir)] = images;
        }

        if (result.Count < 2)
            throw new ClassifierException(
                "Veri setinde en az iki kategori olmalı: seçilen klasörün içinde her kategori için " +
                "resimler içeren ayrı bir alt klasör bulunmalı (ör. daire/, kare/).");
        return result;
    }

    // =====================================================================
    // Modeli yükleme
    // =====================================================================

    public void Load(string path)
    {
        if (!File.Exists(path))
            throw new ClassifierException($"Model dosyası bulunamadı: {path}");

        try
        {
            var model = _ml.Model.Load(path, out var inputSchema);
            var features = inputSchema.GetColumnOrNull(nameof(ImageData.Features));
            if (features is null || features.Value.Type is not VectorDataViewType { Size: ImageFeatureExtractor.FeatureLength })
                throw new ClassifierException("Model dosyası bu uygulamayla eğitilmemiş (özellik vektörü uyumsuz).");
            UseModel(model);
        }
        catch (ClassifierException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new ClassifierException($"Model dosyası okunamadı (bozuk ya da geçersiz): {ex.Message}", ex);
        }
    }

    private void UseModel(ITransformer model)
    {
        var engine = _ml.Model.CreatePredictionEngine<ImageData, ImagePrediction>(model);
        var labels = ReadLabels(engine.OutputSchema);

        lock (_engineLock)
        {
            _engine?.Dispose();
            _engine = engine;
            _labels = labels;
        }
    }

    /// <summary>
    /// Score dizisinin hangi sınıfa ait olduğu, Score sütununun "SlotNames" notundan (annotation) okunur.
    /// </summary>
    private static string[] ReadLabels(DataViewSchema outputSchema)
    {
        var score = outputSchema[nameof(ImagePrediction.Score)];
        if (score.Annotations.Schema.GetColumnOrNull(SlotNamesKind) is null)
            throw new ClassifierException("Modelde sınıf adları bulunamadı.");

        VBuffer<ReadOnlyMemory<char>> names = default;
        score.Annotations.GetValue(SlotNamesKind, ref names);
        return names.DenseValues().Select(name => name.ToString()).ToArray();
    }

    // =====================================================================
    // Tahmin
    // =====================================================================

    public PredictionResult Predict(string imagePath)
    {
        if (!IsReady)
            throw new ClassifierException("Model yüklenmedi. Önce \"Modeli Eğit\" ile bir model eğitin veya model dosyası seçin.");

        var features = ImageFeatureExtractor.Extract(imagePath);

        ImagePrediction prediction;
        string[] labels;
        lock (_engineLock)
        {
            prediction = _engine!.Predict(new ImageData { Features = features });
            labels = _labels;
        }

        var scores = prediction.Score
            .Select((p, i) => new ClassScore(i < labels.Length ? labels[i] : $"Sınıf {i + 1}", p))
            .OrderByDescending(s => s.Probability)
            .ToList();

        return new PredictionResult(imagePath, prediction.PredictedLabel, scores[0].Probability, scores);
    }

    public void Dispose()
    {
        lock (_engineLock)
        {
            _engine?.Dispose();
            _engine = null;
        }
    }
}
