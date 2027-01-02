using MilkNet.Runtime;

namespace MilkNet;

// One loaded policy (milknet_model, or one entry of milknet_model_mix): its pinned files, tier table, angle bins and its own
// inference buffers. Each learned bot runs on one slot for its whole connection (ManagedBot.Brain).
public sealed class ModelSlot : IDisposable
{
    public string Name { get; init; } = "";
    public int Weight { get; init; } = 1;
    public string DisplayVersion { get; set; } = "";
    public int SpecVersion { get; init; } = 1;
    public int FeatureCount => MlController.FeatureCountFor(SpecVersion);
    public PolicyModel? Model { get; set; }
    public InferenceWorker? Worker { get; set; }
    public Dictionary<string, TierParameters>? TierTable { get; set; }
    public string TierTableVersion { get; set; } = "";
    public double[] YawCenters { get; set; } = Array.Empty<double>();
    public double[] PitchCenters { get; set; } = Array.Empty<double>();
    public readonly InferenceJob SyncJob = new();
    public readonly InferenceJob[] AsyncJobs = { new(), new() };
    public int AsyncJobIndex;
    public readonly List<ManagedBot> TickBots = new();

    public void Dispose()
    {
        Worker?.Dispose();
        Worker = null;
        Model?.Dispose();
        Model = null;
    }
}
