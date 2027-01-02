using System.Diagnostics;
using System.Text;

namespace MilkNet;

// Append-only plugin log, also echoed to the server console.
public sealed class MilkNetLog : IDisposable
{
    private readonly StreamWriter writer;
    public bool EchoToConsole { get; set; } = true;   // off in tests outside a server (the console call is native)

    public MilkNetLog(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        writer = new StreamWriter(new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite), Encoding.UTF8)
        {
            AutoFlush = true,
        };
    }

    public void Write(string message)
    {
        string line = $"{DateTime.UtcNow:yyyy-MM-ddTHH:mm:ss.fffZ} {message}";
        writer.WriteLine(line);
        if (EchoToConsole) CounterStrikeSharp.API.Server.PrintToConsole($"[MilkNet] {message}");
    }

    public void Dispose() => writer.Dispose();
}

// Per-tick wall-clock cost of one section of plugin work. Keeps every sample of the current window
// so percentiles are exact; a window is at most a few minutes of ticks.
public sealed class TickCostMeter
{
    private readonly List<double> windowSamples = new();
    private long startTimestamp;
    public long TotalTicks { get; private set; }
    public double TotalMilliseconds { get; private set; }
    public double WorstMilliseconds { get; private set; }
    public long TicksOverTwoMilliseconds { get; private set; }

    public void Begin() => startTimestamp = Stopwatch.GetTimestamp();

    public void End() => Record(Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds);

    public void Record(double elapsedMilliseconds)
    {
        windowSamples.Add(elapsedMilliseconds);
        TotalTicks++;
        TotalMilliseconds += elapsedMilliseconds;
        if (elapsedMilliseconds > WorstMilliseconds) WorstMilliseconds = elapsedMilliseconds;
        if (elapsedMilliseconds > 2.0) TicksOverTwoMilliseconds++;
    }

    public string DescribeWindowAndReset()
    {
        if (windowSamples.Count == 0) return "n=0";
        windowSamples.Sort();
        double Percentile(double fraction) => windowSamples[Math.Min(windowSamples.Count - 1, (int)(fraction * windowSamples.Count))];
        double average = windowSamples.Average();
        string description =
            $"n={windowSamples.Count} avg_ms={average:F4} p50_ms={Percentile(0.5):F4} p99_ms={Percentile(0.99):F4} max_ms={windowSamples[^1]:F4}";
        windowSamples.Clear();
        return description;
    }

    public string DescribeTotals() =>
        $"ticks={TotalTicks} avg_ms={(TotalTicks > 0 ? TotalMilliseconds / TotalTicks : 0):F4} worst_ms={WorstMilliseconds:F4} over_2ms={TicksOverTwoMilliseconds}";
}
