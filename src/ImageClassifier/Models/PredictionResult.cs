namespace ImageClassifier.Models;

/// <summary>Bir sınıfın olasılığı (arayüzdeki çubuklar için).</summary>
public sealed record ClassScore(string Label, float Probability)
{
    public double Percent => Probability * 100.0;
    public string PercentText => $"%{Percent:0.0}";
}

/// <summary>Bir görüntü için tahmin sonucu.</summary>
public sealed record PredictionResult(string FilePath, string Label, float Confidence, IReadOnlyList<ClassScore> Scores)
{
    public string FileName => Path.GetFileName(FilePath);
    public string ConfidenceText => $"%{Confidence * 100:0.0}";

    /// <summary>Görüntünün bulunduğu klasörün adı bir kategori adıysa gerçek etiket kabul edilir (toplu tahminde).</summary>
    public string? ActualLabel { get; init; }

    public bool? IsCorrect => ActualLabel is null ? null : string.Equals(ActualLabel, Label, StringComparison.OrdinalIgnoreCase);

    public string Summary => IsCorrect switch
    {
        true => $"✓  {FileName}  →  {Label}  ({ConfidenceText})",
        false => $"✗  {FileName}  →  {Label}  ({ConfidenceText}) · gerçek: {ActualLabel}",
        _ => $"•  {FileName}  →  {Label}  ({ConfidenceText})"
    };
}

/// <summary>Eğitim sonrası özet bilgiler.</summary>
public sealed record TrainingReport(
    IReadOnlyDictionary<string, int> ImagesPerLabel,
    int SkippedFiles,
    double ValidationAccuracy,
    double ValidationLogLoss,
    int ValidationCount,
    TimeSpan Duration)
{
    public int TotalImages => ImagesPerLabel.Values.Sum();
}
