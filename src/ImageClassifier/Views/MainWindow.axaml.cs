using System.Text;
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
    private List<PredictionResult> _batchResults = new();
    private bool _busy;

    public MainWindow()
    {
        InitializeComponent();

        BatchList.SelectionChanged += (_, _) =>
        {
            if (BatchList.SelectedItem is PredictionResult result && ShowImage(result.FilePath))
                ShowResult(result);
        };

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
    // Toplu tahmin ve CSV'ye kaydetme
    // =====================================================================

    private async void OnBatchClick(object? sender, RoutedEventArgs e)
    {
        HideMessage();
        if (!_classifier.IsReady)
        {
            ShowMessage("Model yüklü değil; önce \"Modeli Eğit\"e basın.", isError: true);
            return;
        }

        var folders = await StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
        {
            Title = "Tahmin edilecek görüntülerin klasörünü seç",
            AllowMultiple = false
        });
        if (folders.Count == 0) return;

        var folder = folders[0].TryGetLocalPath();
        if (folder is null)
        {
            ShowMessage("Seçilen klasöre erişilemedi.", isError: true);
            return;
        }

        List<string> files;
        try
        {
            files = Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories)
                .Where(AppPaths.IsImageFile)
                .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
                .ToList();
        }
        catch (Exception ex)
        {
            ShowMessage($"Klasör okunamadı: {ex.Message}", isError: true);
            return;
        }

        if (files.Count == 0)
        {
            ShowMessage("Seçilen klasörde (alt klasörler dahil) resim dosyası bulunamadı.", isError: true);
            return;
        }

        SetBusy(true);
        BatchProgress.Value = 0;
        BatchProgress.IsVisible = true;
        var knownLabels = _classifier.Labels.ToHashSet(StringComparer.OrdinalIgnoreCase);
        IProgress<int> progress = new Progress<int>(done =>
        {
            BatchProgress.Value = done * 100.0 / files.Count;
            BatchSummaryText.Text = $"İşleniyor... {done}/{files.Count}";
        });

        try
        {
            var (results, errors) = await Task.Run(() =>
            {
                var list = new List<PredictionResult>();
                var failed = new List<string>();
                for (var i = 0; i < files.Count; i++)
                {
                    try
                    {
                        var result = _classifier.Predict(files[i]);
                        // Görüntü bir kategori adlı klasördeyse (ör. test/kare/...) gerçek etiket odur.
                        var parent = Path.GetFileName(Path.GetDirectoryName(files[i])) ?? string.Empty;
                        list.Add(knownLabels.Contains(parent) ? result with { ActualLabel = parent } : result);
                    }
                    catch (ClassifierException ex)
                    {
                        failed.Add(ex.Message);
                    }
                    progress.Report(i + 1);
                }
                return (list, failed);
            });

            _batchResults = results;
            BatchList.ItemsSource = results;
            BatchSummaryText.Text = FormatBatchSummary(results, errors.Count);
            if (errors.Count > 0)
                ShowMessage($"{errors.Count} dosya işlenemedi. İlki: {errors[0]}", isError: true);
            else
                ShowMessage($"{results.Count} görüntü sınıflandırıldı.", isError: false);
        }
        catch (Exception ex)
        {
            ShowMessage($"Toplu tahmin sırasında beklenmeyen hata: {ex.Message}", isError: true);
        }
        finally
        {
            BatchProgress.IsVisible = false;
            SetBusy(false);
        }
    }

    private static string FormatBatchSummary(IReadOnlyList<PredictionResult> results, int errorCount)
    {
        if (results.Count == 0)
            return $"Hiçbir görüntü sınıflandırılamadı · hatalı dosya: {errorCount}";

        var text = $"{results.Count} görüntü sınıflandırıldı";
        var labeled = results.Where(r => r.IsCorrect is not null).ToList();
        if (labeled.Count > 0)
        {
            var correct = labeled.Count(r => r.IsCorrect == true);
            text += $" · doğru: {correct}/{labeled.Count} (%{correct * 100.0 / labeled.Count:0.0})";
        }
        var perLabel = results.GroupBy(r => r.Label).OrderBy(g => g.Key).Select(g => $"{g.Key} {g.Count()}");
        text += Environment.NewLine + "Tahmin dağılımı: " + string.Join(", ", perLabel);
        if (errorCount > 0) text += $" · hatalı dosya: {errorCount}";
        return text;
    }

    private async void OnSaveCsvClick(object? sender, RoutedEventArgs e)
    {
        HideMessage();
        if (_batchResults.Count == 0)
        {
            ShowMessage("Kaydedilecek sonuç yok; önce \"Klasörü Tahmin Et\" ile toplu tahmin yapın.", isError: true);
            return;
        }

        var file = await StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
        {
            Title = "Tahmin sonuçlarını kaydet",
            SuggestedFileName = $"tahminler_{DateTime.Now:yyyyMMdd_HHmm}.csv",
            DefaultExtension = "csv",
            FileTypeChoices = new[] { new FilePickerFileType("CSV dosyası") { Patterns = new[] { "*.csv" } } }
        });
        if (file is null) return;

        try
        {
            var csv = CsvExporter.Build(_batchResults, _classifier.Labels);
            var encoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: true); // BOM: Excel Türkçe karakterleri doğru açar.
            var localPath = file.TryGetLocalPath();
            if (localPath is not null)
            {
                await File.WriteAllTextAsync(localPath, csv, encoding);
            }
            else
            {
                await using var stream = await file.OpenWriteAsync();
                await using var writer = new StreamWriter(stream, encoding);
                await writer.WriteAsync(csv);
            }
            ShowMessage($"{_batchResults.Count} sonuç kaydedildi: {localPath ?? file.Name}", isError: false);
        }
        catch (Exception ex)
        {
            ShowMessage($"Dosya kaydedilemedi: {ex.Message}", isError: true);
        }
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
        BatchButton.IsEnabled = !_busy && _classifier.IsReady;
        SaveCsvButton.IsEnabled = !_busy && _batchResults.Count > 0;
        BatchList.IsEnabled = !_busy;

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
