namespace ImageClassifier.Services;

/// <summary>Kullanıcıya doğrudan gösterilebilecek, anlaşılır mesajlı hata.</summary>
public sealed class ClassifierException : Exception
{
    public ClassifierException(string message, Exception? inner = null) : base(message, inner) { }
}
