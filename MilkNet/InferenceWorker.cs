using MilkNet.Runtime;

namespace MilkNet;

// One batched policy call: inputs gathered on the game thread, outputs filled by whoever runs it.
public sealed class InferenceJob
{
    public int Bots;
    public float[] Features = new float[16 * FeatureExtractorV3.MaxFeatureCount];
    public long[] MapIds = new long[16];
    public float[] Intent = new float[16];
    public float[] PreviousAction = new float[16 * PolicyModel.PreviousActionSize];
    public float[] AnchorScale = new float[16];
    public long[] WeaponIds = new long[16];   // exact weapon vocabulary index per bot (WeaponVocabulary)
    public float[] Hidden = new float[PolicyModel.HiddenLayers * 16 * PolicyModel.HiddenSize];
    public readonly List<(int Slot, int LifeSerial)> BotKeys = new();
    public readonly PolicyOutputs Outputs = new();
    public string? Error;
    public int SubmittedTick;

    public void EnsureCapacity(int bots)
    {
        if (MapIds.Length >= bots) return;
        int capacity = Math.Max(bots, MapIds.Length * 2);
        Features = new float[capacity * FeatureExtractorV3.MaxFeatureCount];
        MapIds = new long[capacity];
        Intent = new float[capacity];
        PreviousAction = new float[capacity * PolicyModel.PreviousActionSize];
        AnchorScale = new float[capacity];
        WeaponIds = new long[capacity];
        Hidden = new float[PolicyModel.HiddenLayers * capacity * PolicyModel.HiddenSize];
    }

    public void Run(PolicyModel model)
    {
        Error = null;
        try { model.Run(Bots, Features, MapIds, PreviousAction, Intent, Hidden, AnchorScale, Outputs, WeaponIds); }
        catch (Exception error) { Error = $"{error.GetType().Name}: {error.Message}"; }
    }
}

// Async inference mode: a dedicated background thread runs one job at a time; the game thread submits at tick t
// and collects at tick t+1 (one tick of extra action delay, no inference on the game thread).
public sealed class InferenceWorker : IDisposable
{
    private readonly PolicyModel model;
    private readonly Thread thread;
    private readonly SemaphoreSlim jobReady = new(0);
    private volatile InferenceJob? pendingJob;
    private volatile bool jobDone;
    private volatile bool stopping;

    public InferenceWorker(PolicyModel model)
    {
        this.model = model;
        thread = new Thread(Loop) { IsBackground = true, Name = "milknet-inference" };
        thread.Start();
    }

    public bool Busy => pendingJob != null && !jobDone;

    public bool Submit(InferenceJob job)
    {
        if (pendingJob != null) return false;
        jobDone = false;
        pendingJob = job;
        jobReady.Release();
        return true;
    }

    // Returns the finished job (and clears it), or null while it is still running / nothing was submitted.
    public InferenceJob? TryCollect()
    {
        var job = pendingJob;
        if (job == null || !jobDone) return null;
        pendingJob = null;
        return job;
    }

    private void Loop()
    {
        while (!stopping)
        {
            jobReady.Wait();
            if (stopping) break;
            var job = pendingJob;
            if (job == null) continue;
            job.Run(model);
            jobDone = true;
        }
    }

    public void Dispose()
    {
        stopping = true;
        jobReady.Release();
        thread.Join(1000);
        jobReady.Dispose();
    }
}
