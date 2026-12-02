namespace ImageClassifier.Services;

/// <summary>Uygulamanın dosya konumları.</summary>
public static class AppPaths
{
    /// <summary>Eğitilen modelin saklandığı klasör (macOS: ~/Library/Application Support, Windows: %LOCALAPPDATA%).</summary>
    public static string Root { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "YMH219-ImageClassifier");

    /// <summary>ML.NET model dosyası (ITransformer + giriş şeması, zip biçiminde).</summary>
    public static string ModelFile => Path.Combine(Root, "model.zip");

    public static readonly string[] ImageExtensions = { ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp" };

    public static bool IsImageFile(string path) =>
        ImageExtensions.Contains(Path.GetExtension(path).ToLowerInvariant());

    /// <summary>
    /// Repodaki örnek veri setini bulur: çalışan programın klasöründen yukarı doğru
    /// "dataset" klasörü aranır (Rider/dotnet run ile bin/Debug/... altından çalışır).
    /// </summary>
    public static string? FindBundledDataset(string split)
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            var candidate = Path.Combine(dir.FullName, "dataset", split);
            if (Directory.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }
        return null;
    }
}
