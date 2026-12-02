using SkiaSharp;

namespace ImageClassifier.Services;

/// <summary>
/// Görüntüyü ML.NET'in işleyebileceği sabit uzunlukta bir sayı dizisine (özellik vektörü) çevirir.
///
/// Adımlar:
/// 1. Görüntü çözülür ve 64×64'e küçültülür, gri tonlamaya çevrilir.
/// 2. Kenar piksellerinin ortancası "arka plan tonu" kabul edilir; her pikselin bu tondan farkı
///    nesneyi öne çıkaran bir "nesne haritası" verir (açık/koyu arka plan farkı ortadan kalkar).
/// 3. Nesne haritasında belirgin piksellerin sınır kutusu bulunur ve görüntü bu kutuya kırpılır
///    (nesnenin konumu ve boyutu etkisiz hale gelir).
/// 4. Kırpılan bölge 16×16'ya örneklenir ve 0–1 aralığına ölçeklenir → 256 sayılık vektör.
/// </summary>
public static class ImageFeatureExtractor
{
    private const int WorkSize = 64;
    public const int GridSize = 16;
    public const int FeatureLength = GridSize * GridSize;

    /// <summary>Nesne haritasında en yüksek değerin bu oranından büyük pikseller nesneye ait sayılır.</summary>
    private const float ObjectThreshold = 0.5f;

    /// <summary>Arka plandan en fazla bu kadar farklı olan görüntü "tek renk" sayılır.</summary>
    private const float MinContrast = 0.04f;

    public static float[] Extract(string path)
    {
        if (!File.Exists(path))
            throw new ClassifierException($"Dosya bulunamadı: {path}");

        SKBitmap? decoded;
        try
        {
            decoded = SKBitmap.Decode(path);
        }
        catch (Exception ex)
        {
            throw new ClassifierException($"\"{Path.GetFileName(path)}\" okunamadı: {ex.Message}", ex);
        }

        if (decoded is null || decoded.Width == 0 || decoded.Height == 0)
        {
            decoded?.Dispose();
            throw new ClassifierException($"\"{Path.GetFileName(path)}\" geçerli bir resim dosyası değil.");
        }

        using (decoded)
            return Extract(decoded, Path.GetFileName(path));
    }

    public static float[] Extract(SKBitmap source, string name)
    {
        var gray = ToGray(source);
        var background = BorderMedian(gray);

        // 2. Nesne haritası: arka plan tonundan mutlak fark.
        var map = new float[WorkSize, WorkSize];
        float max = 0;
        for (var y = 0; y < WorkSize; y++)
        for (var x = 0; x < WorkSize; x++)
        {
            var v = Math.Abs(gray[y, x] - background);
            map[y, x] = v;
            if (v > max) max = v;
        }

        if (max < MinContrast)
            throw new ClassifierException($"\"{name}\" içinde arka plandan ayırt edilebilir bir nesne bulunamadı (görüntü tek renk).");

        // 3. Belirgin piksellerin sınır kutusu.
        int minX = WorkSize, minY = WorkSize, maxX = -1, maxY = -1;
        var limit = max * ObjectThreshold;
        for (var y = 0; y < WorkSize; y++)
        for (var x = 0; x < WorkSize; x++)
        {
            if (map[y, x] <= limit) continue;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
        }

        // 4. Kutuyu 16×16 ızgaraya örnekle (çift doğrusal enterpolasyon) ve 0–1'e ölçekle.
        var features = new float[FeatureLength];
        float boxW = maxX - minX + 1, boxH = maxY - minY + 1;
        for (var gy = 0; gy < GridSize; gy++)
        for (var gx = 0; gx < GridSize; gx++)
        {
            var sx = minX + (gx + 0.5f) * boxW / GridSize - 0.5f;
            var sy = minY + (gy + 0.5f) * boxH / GridSize - 0.5f;
            features[gy * GridSize + gx] = Sample(map, sx, sy) / max;
        }
        return features;
    }

    /// <summary>64×64'e küçültüp gri tonlamaya çevirir (0–1).</summary>
    private static float[,] ToGray(SKBitmap source)
    {
        var info = new SKImageInfo(WorkSize, WorkSize, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        using var small = source.Resize(info, SKFilterQuality.Medium)
                          ?? throw new ClassifierException("Görüntü yeniden boyutlandırılamadı.");

        var gray = new float[WorkSize, WorkSize];
        for (var y = 0; y < WorkSize; y++)
        for (var x = 0; x < WorkSize; x++)
        {
            var c = small.GetPixel(x, y);
            // Saydam pikseller beyaz zemin üzerindeymiş gibi değerlendirilir.
            var a = c.Alpha / 255f;
            var r = c.Red / 255f * a + (1 - a);
            var g = c.Green / 255f * a + (1 - a);
            var b = c.Blue / 255f * a + (1 - a);
            gray[y, x] = 0.299f * r + 0.587f * g + 0.114f * b;
        }
        return gray;
    }

    /// <summary>Kenardaki piksellerin ortancası: gürültüye ve kenara değen nesneye karşı ortalamadan daha dayanıklı.</summary>
    private static float BorderMedian(float[,] gray)
    {
        var border = new List<float>(WorkSize * 4);
        for (var i = 0; i < WorkSize; i++)
        {
            border.Add(gray[0, i]);
            border.Add(gray[WorkSize - 1, i]);
            border.Add(gray[i, 0]);
            border.Add(gray[i, WorkSize - 1]);
        }
        border.Sort();
        return border[border.Count / 2];
    }

    private static float Sample(float[,] map, float x, float y)
    {
        x = Math.Clamp(x, 0, WorkSize - 1);
        y = Math.Clamp(y, 0, WorkSize - 1);
        int x0 = (int)x, y0 = (int)y;
        int x1 = Math.Min(x0 + 1, WorkSize - 1), y1 = Math.Min(y0 + 1, WorkSize - 1);
        float fx = x - x0, fy = y - y0;
        var top = map[y0, x0] * (1 - fx) + map[y0, x1] * fx;
        var bottom = map[y1, x0] * (1 - fx) + map[y1, x1] * fx;
        return top * (1 - fy) + bottom * fy;
    }
}
