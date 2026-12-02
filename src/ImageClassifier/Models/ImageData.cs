using Microsoft.ML.Data;
using ImageClassifier.Services;

namespace ImageClassifier.Models;

/// <summary>
/// ML.NET'e verilen tek satır: görüntüden çıkarılan özellik vektörü ve (eğitimde) etiketi.
/// </summary>
public sealed class ImageData
{
    /// <summary>Kategori adı (klasör adı). Tahminde kullanılmaz, boş bırakılabilir.</summary>
    public string Label { get; set; } = string.Empty;

    /// <summary>Görüntünün sayısal karşılığı (bkz. <see cref="ImageFeatureExtractor"/>).</summary>
    [VectorType(ImageFeatureExtractor.FeatureLength)]
    public float[] Features { get; set; } = Array.Empty<float>();
}

/// <summary>Modelin çıktısı: tahmin edilen etiket ve her sınıf için olasılık.</summary>
public sealed class ImagePrediction
{
    public string PredictedLabel { get; set; } = string.Empty;

    /// <summary>Sınıf olasılıkları; sıra, modeldeki etiket sırasıyla aynıdır.</summary>
    public float[] Score { get; set; } = Array.Empty<float>();
}
