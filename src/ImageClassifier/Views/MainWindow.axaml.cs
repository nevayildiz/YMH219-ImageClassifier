using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using ImageClassifier.Models;
using ImageClassifier.Services;

namespace ImageClassifier.Views;

public partial class MainWindow : Window
{
    private readonly ImageClassifierService _classifier = new();

    private string? _datasetFolder = AppPaths.FindBundledDataset("train");
    private string? _currentImagePath;
    private Bitmap? _currentBitmap;
    private bool _busy;

    public MainWindow()
    {
        InitializeComponent();

        UpdateDatasetText();
        LoadSavedModel();
        UpdateUi();

        Closed += (_, _) =>
        {
            _classifier.Dispose();
            _currentBitmap?.Dispose();
        };
    }

    // =====================================================================
    // Model: başlangıçta yükleme, eğitim, dosyadan açma
    // =====================================================================

    private void LoadSavedModel()
    {
        if (!File.Exists(AppPaths.ModelFile))
        {
            ModelInfoText.Text = "Henüz eğitilmiş model yok. Veri setini kontrol edip \"Modeli Eğit\"e basın.";
            return;
        }

        try
        {
            _classifier.Load(AppPaths.ModelFile);
            ModelInfoText.Text = $"Kayıtlı model yüklendi · {AppPaths.ModelFile}";
        }
        catch (ClassifierException ex)
        {
            ModelInfoText.Text = "Kayıtlı model yüklenemedi; modeli yeniden eğitin.";
            ShowMessage(ex.Message, isError: true);
        }
    }

    private async void OnChooseDatasetClick(object? sender, RoutedEventArgs e)
    {
        HideMessage();
        var folders = await StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = "Veri seti klasörünü seç (her kategori ayrı alt klasörde)",
            AllowMultiple = false
        });
        if (folders.Count == 0) return;

        var path = folders[0].TryGetLocalPath();
        if (path is null)
        {
            ShowMessage("Seçilen klasöre erişilemedi.", isError: true);
            return;
        }

        try
        {
            var scan = ImageClassifierService.ScanDataset(path);
            _datasetFolder = path;
            UpdateDatasetText();
            ShowMessage($"Veri seti seçildi: {scan.Count} kategori, {scan.Values.Sum(l => l.Count)} görüntü.", isError: false);
        }
        catch (ClassifierException ex)
        {
            ShowMessage(ex.Message, isError: true);
        }
        UpdateUi();
    }

    private async void OnTrainClick(object? sender, RoutedEventArgs e)
    {
        HideMessage();
        if (_datasetFolder is null)
        {
            ShowMessage("Önce \"Veri Seti Seç\" ile bir veri seti klasörü seçin.", isError: true);
            return;
        }

        SetBusy(true);
        TrainProgress.IsVisible = true;
        var progress = new Progress<string>(text => ModelInfoText.Text = text);
        var folder = _datasetFolder;

        try
        {
            var report = await Task.Run(() => _classifier.Train(folder, progress));
            ModelInfoText.Text = FormatReport(report);
            ShowMessage("Model eğitildi ve kaydedildi.", isError: false);

            if (_currentImagePath is not null)
                await PredictAsync(_currentImagePath);
        }
        catch (ClassifierException ex)
        {
            ModelInfoText.Text = _classifier.IsReady ? "Önceki model kullanılmaya devam ediyor." : "Model eğitilemedi.";
            ShowMessage(ex.Message, isError: true);
        }
        catch (Exception ex)
        {
            ModelInfoText.Text = "Model eğitilemedi.";
            ShowMessage($"Eğitim sırasında beklenmeyen hata: {ex.Message}", isError: true);
        }
        finally
        {
            TrainProgress.IsVisible = false;
            SetBusy(false);
        }
    }

    private static string FormatReport(TrainingReport report)
    {
        var lines = new List<string>
        {
            $"Kategoriler ({report.ImagesPerLabel.Count}): " +
            string.Join(", ", report.ImagesPerLabel.OrderBy(p => p.Key).Select(p => $"{p.Key} {p.Value}")),
            $"Toplam {report.TotalImages} görüntü · eğitim süresi {report.Duration.TotalSeconds:0.0} sn"
        };
        if (report.ValidationCount > 0)
            lines.Add($"Doğrulama (%20, {report.ValidationCount} görüntü): doğruluk %{report.ValidationAccuracy * 100:0.0}" +
                      $" · log-loss {report.ValidationLogLoss:0.000}");
        if (report.SkippedFiles > 0)
            lines.Add($"Okunamadığı için atlanan dosya: {report.SkippedFiles}");
        lines.Add($"Kaydedildi: {AppPaths.ModelFile}");
        return string.Join(Environment.NewLine, lines);
    }

    private async void OnOpenModelClick(object? sender, RoutedEventArgs e)
    {
        HideMessage();
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "ML.NET model dosyası seç",
            AllowMultiple = false,
            FileTypeFilter = new[] { new FilePickerFileType("ML.NET model (zip)") { Patterns = new[] { "*.zip" } } }
        });
        if (files.Count == 0) return;

        var path = files[0].TryGetLocalPath();
        if (path is null)
        {
            ShowMessage("Seçilen dosyaya erişilemedi.", isError: true);
            return;
        }

        try
        {
            _classifier.Load(path);
            ModelInfoText.Text = $"Model yüklendi · {path}";
            ShowMessage($"Model yüklendi ({_classifier.Labels.Count} sınıf).", isError: false);
            if (_currentImagePath is not null)
                await PredictAsync(_currentImagePath);
        }
        catch (ClassifierException ex)
        {
            ShowMessage(ex.Message, isError: true);
        }
        UpdateUi();
    }

    // =====================================================================
    // Görüntü seçme ve tahmin
    // =====================================================================

    private static readonly FilePickerFileType ImageFileType = new("Resim dosyaları")
    {
        Patterns = AppPaths.ImageExtensions.Select(ext => "*" + ext).ToArray()
    };

    private async void OnOpenImageClick(object? sender, RoutedEventArgs e)
    {
        HideMessage();
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Sınıflandırılacak görüntüyü seç",
            AllowMultiple = false,
            FileTypeFilter = new[] { ImageFileType, FilePickerFileTypes.All }
        });
        if (files.Count == 0) return;

        var path = files[0].TryGetLocalPath();
        if (path is null)
        {
            ShowMessage("Seçilen dosyaya erişilemedi.", isError: true);
            return;
        }

        if (!ShowImage(path)) return;

        if (!_classifier.IsReady)
        {
            ClearResult("Model yok: önce \"Modeli Eğit\"e basın.");
            ShowMessage("Görüntü gösteriliyor ama model yüklü değil; önce modeli eğitin.", isError: true);
            return;
        }
        await PredictAsync(path);
    }

    /// <summary>Görüntüyü önizleme alanına yükler. Dosya resim değilse hata gösterir.</summary>
    private bool ShowImage(string path)
    {
        Bitmap bitmap;
        try
        {
            bitmap = new Bitmap(path);
        }
        catch (Exception)
        {
            ShowMessage($"\"{Path.GetFileName(path)}\" bir resim olarak açılamadı.", isError: true);
            return false;
        }

        var old = _currentBitmap;
        _currentBitmap = bitmap;
        _currentImagePath = path;
        PreviewImage.Source = bitmap;
        PlaceholderText.IsVisible = false;
        old?.Dispose();

        InfoText.Text = $"{Path.GetFileName(path)} · {bitmap.PixelSize.Width}×{bitmap.PixelSize.Height}";
        return true;
    }

    private async Task PredictAsync(string path)
    {
        try
        {
            var result = await Task.Run(() => _classifier.Predict(path));
            ShowResult(result);
        }
        catch (ClassifierException ex)
        {
            ClearResult("Tahmin yapılamadı.");
            ShowMessage(ex.Message, isError: true);
        }
        catch (Exception ex)
        {
            ClearResult("Tahmin yapılamadı.");
            ShowMessage($"Tahmin sırasında beklenmeyen hata: {ex.Message}", isError: true);
        }
    }

    private void ShowResult(PredictionResult result)
    {
        PredictedLabelText.Text = result.Label;
        PredictedLabelText.Foreground = result.Confidence >= 0.6f
            ? new SolidColorBrush(Color.Parse("#2E7D32"))
            : new SolidColorBrush(Color.Parse("#E65100"));
        ConfidenceText.Text = result.Confidence >= 0.6f
            ? $"Güven skoru: {result.ConfidenceText}"
            : $"Güven skoru: {result.ConfidenceText} (düşük: model bu görüntüden emin değil)";
        ScoresList.ItemsSource = result.Scores;
    }

    private void ClearResult(string message)
    {
        PredictedLabelText.Text = "—";
        PredictedLabelText.Foreground = Brushes.Black;
        ConfidenceText.Text = message;
        ScoresList.ItemsSource = null;
    }

    // =====================================================================
    // Arayüz yardımcıları
    // =====================================================================

    private void UpdateDatasetText() =>
        DatasetPathText.Text = _datasetFolder ?? "Seçilmedi (repodaki dataset/train klasörü bulunamadı)";

    private void SetBusy(bool busy)
    {
        _busy = busy;
        UpdateUi();
    }

    private void UpdateUi()
    {
        ChooseDatasetButton.IsEnabled = !_busy;
        TrainButton.IsEnabled = !_busy && _datasetFolder is not null;
        OpenModelButton.IsEnabled = !_busy;
        OpenImageButton.IsEnabled = !_busy;

        if (_classifier.IsReady)
        {
            StatusDot.Fill = new SolidColorBrush(Color.Parse("#2E7D32"));
            StatusText.Text = $"Model: Hazır ({string.Join(", ", _classifier.Labels)})";
        }
        else
        {
            StatusDot.Fill = Brushes.Gray;
            StatusText.Text = "Model: Yok";
        }
    }

    private void ShowMessage(string text, bool isError)
    {
        MessageText.Text = text;
        MessageText.Foreground = isError
            ? new SolidColorBrush(Color.Parse("#C62828"))
            : new SolidColorBrush(Color.Parse("#2E7D32"));
        MessageText.IsVisible = true;
    }

    private void HideMessage() => MessageText.IsVisible = false;
}
