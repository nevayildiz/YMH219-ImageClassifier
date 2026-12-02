using System.Globalization;
using System.Text;
using ImageClassifier.Models;

namespace ImageClassifier.Services;

/// <summary>
/// Toplu tahmin sonuçlarını CSV metnine çevirir. Ayraç olarak noktalı virgül kullanılır;
/// böylece ondalık virgül kullanan Türkçe Excel'de de sütunlar doğru ayrılır.
/// </summary>
public static class CsvExporter
{
    private const char Separator = ';';

    public static string Build(IEnumerable<PredictionResult> results, IReadOnlyList<string> labels)
    {
        var culture = CultureInfo.CurrentCulture;
        var sb = new StringBuilder();

        var header = new List<string> { "Dosya", "Tahmin", "Güven", "Gerçek", "Doğru mu" };
        header.AddRange(labels.Select(label => $"P({label})"));
        sb.AppendLine(string.Join(Separator, header.Select(Escape)));

        foreach (var r in results)
        {
            var row = new List<string>
            {
                r.FilePath,
                r.Label,
                r.Confidence.ToString("0.0000", culture),
                r.ActualLabel ?? string.Empty,
                r.IsCorrect switch { true => "Evet", false => "Hayır", _ => string.Empty }
            };
            foreach (var label in labels)
            {
                var score = r.Scores.FirstOrDefault(s => s.Label == label);
                row.Add(score is null ? string.Empty : score.Probability.ToString("0.0000", culture));
            }
            sb.AppendLine(string.Join(Separator, row.Select(Escape)));
        }
        return sb.ToString();
    }

    private static string Escape(string value) =>
        value.IndexOfAny(new[] { Separator, '"', '\n', '\r' }) >= 0
            ? "\"" + value.Replace("\"", "\"\"") + "\""
            : value;
}
