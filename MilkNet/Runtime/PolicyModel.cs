using System.Security.Cryptography;
using Microsoft.ML.OnnxRuntime;

namespace MilkNet.Runtime;

// Batched outputs of one policy call, laid out [bots, width] (hidden [2, bots, 256]).
public sealed class PolicyOutputs
{
    public int Bots;
    public float[] YawLogits = Array.Empty<float>();
    public float[] PitchLogits = Array.Empty<float>();
    public float[] MoveLogits = Array.Empty<float>();
    public float[] ButtonLogits = Array.Empty<float>();
    public float[] IntentLogits = Array.Empty<float>();
    public float[] HiddenOut = Array.Empty<float>();
    public double InferenceMilliseconds;
}

// The stateful step policy (docs/TIERS.md §1). Verifies the file hash and the graph's input/output names at load
// time and throws on any mismatch, so the caller can fail closed.
public sealed class PolicyModel : IDisposable
{
    public const int HiddenLayers = 2;
    public const int HiddenSize = 256;
    public const int PreviousActionSize = 17;
    public static readonly string[] InputNames = { "features", "map_id", "previous_action", "intent", "hidden", "anchor_scale" };
    public bool HasWeaponInput { get; }   // models with a weapon embedding take an extra int64 [bots] input "weapon_id"
    public static readonly string[] OutputNames = { "yaw_logits", "pitch_logits", "move_logits", "button_logits", "intent_logits", "hidden_out" };
    private static readonly int[] OutputWidths = { TierRuntime.YawBins, TierRuntime.PitchBins, TierRuntime.MoveClasses, TierRuntime.Buttons, 2 };

    private readonly InferenceSession session;
    private readonly RunOptions runOptions = new();
    public string Sha256 { get; }
    public int IntraOpThreads { get; }

    public int FeatureCount { get; }

    public PolicyModel(string modelPath, string expectedSha256, int intraOpThreads, int featureCount = FeatureSpec.FeatureCount)
    {
        FeatureCount = featureCount;
        byte[] modelBytes = File.ReadAllBytes(modelPath);
        Sha256 = Convert.ToHexStringLower(SHA256.HashData(modelBytes));
        if (!string.Equals(Sha256, expectedSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"model sha256 {Sha256} != expected {expectedSha256}");
        IntraOpThreads = Math.Max(1, intraOpThreads);
        var options = new SessionOptions
        {
            IntraOpNumThreads = IntraOpThreads,
            InterOpNumThreads = 1,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };
        // A busy-waiting thread pool would steal CPU from the game server's main thread.
        options.AddSessionConfigEntry("session.intra_op.allow_spinning", "0");
        session = new InferenceSession(modelBytes, options);

        var inputs = session.InputMetadata;
        var outputs = session.OutputMetadata;
        HasWeaponInput = inputs.ContainsKey("weapon_id");
        if (!inputs.Keys.Where(name => name != "weapon_id").OrderBy(name => name).SequenceEqual(InputNames.OrderBy(name => name)))
            throw new InvalidDataException($"model inputs [{string.Join(",", inputs.Keys)}] != [{string.Join(",", InputNames)}]");
        if (!outputs.Keys.OrderBy(name => name).SequenceEqual(OutputNames.OrderBy(name => name)))
            throw new InvalidDataException($"model outputs [{string.Join(",", outputs.Keys)}] != [{string.Join(",", OutputNames)}]");
        if (inputs["features"].ElementType != typeof(float) || inputs["map_id"].ElementType != typeof(long) ||
            inputs["intent"].ElementType != typeof(float) || inputs["hidden"].ElementType != typeof(float) ||
            inputs["previous_action"].ElementType != typeof(float) || inputs["anchor_scale"].ElementType != typeof(float))
            throw new InvalidDataException("model input element types differ from the contract");
        var featureDimensions = inputs["features"].Dimensions;
        if (featureDimensions.Length != 2 || featureDimensions[1] != FeatureCount)
            throw new InvalidDataException($"features input shape [{string.Join(",", featureDimensions)}] is not [bots,{FeatureCount}]");
        var previousDimensions = inputs["previous_action"].Dimensions;
        if (previousDimensions.Length != 2 || previousDimensions[1] != PreviousActionSize)
            throw new InvalidDataException($"previous_action input shape [{string.Join(",", previousDimensions)}] is not [bots,{PreviousActionSize}]");
        var hiddenDimensions = inputs["hidden"].Dimensions;
        if (hiddenDimensions.Length != 3 || hiddenDimensions[0] != HiddenLayers || hiddenDimensions[2] != HiddenSize)
            throw new InvalidDataException($"hidden input shape [{string.Join(",", hiddenDimensions)}] is not [2,bots,256]");
        for (int outputIndex = 0; outputIndex < OutputWidths.Length; outputIndex++)
        {
            var dimensions = outputs[OutputNames[outputIndex]].Dimensions;
            if (dimensions.Length != 2 || dimensions[1] != OutputWidths[outputIndex])
                throw new InvalidDataException($"{OutputNames[outputIndex]} shape [{string.Join(",", dimensions)}] width != {OutputWidths[outputIndex]}");
        }
    }

    public string DescribeGraph() =>
        "inputs " + string.Join(" ", session.InputMetadata.Select(pair => $"{pair.Key}[{string.Join(",", pair.Value.Dimensions)}]")) +
        " outputs " + string.Join(" ", session.OutputMetadata.Select(pair => $"{pair.Key}[{string.Join(",", pair.Value.Dimensions)}]"));

    // features [bots*87], mapIds [bots], previousAction [bots*17] (held keys applied last tick, TierRuntime.FillPreviousAction),
    // intent [bots], hidden [2*bots*256], anchorScale [bots] (tier aim_anchor_scale) -> outputs (arrays are reused when big enough).
    public void Run(int bots, float[] features, long[] mapIds, float[] previousAction, float[] intent, float[] hidden, float[] anchorScale,
                    PolicyOutputs outputs, long[]? weaponIds = null)
    {
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        using var featureValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, features.AsMemory(0, bots * FeatureCount), new long[] { bots, FeatureCount });
        using var mapValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, mapIds.AsMemory(0, bots), new long[] { bots });
        using var previousValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, previousAction.AsMemory(0, bots * PreviousActionSize), new long[] { bots, PreviousActionSize });
        using var anchorValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, anchorScale.AsMemory(0, bots), new long[] { bots });
        using var intentValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, intent.AsMemory(0, bots), new long[] { bots });
        using var hiddenValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, hidden.AsMemory(0, HiddenLayers * bots * HiddenSize), new long[] { HiddenLayers, bots, HiddenSize });
        using var weaponValue = HasWeaponInput ? OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, (weaponIds ?? new long[bots]).AsMemory(0, bots), new long[] { bots }) : null;
        var names = HasWeaponInput ? InputNames.Append("weapon_id").ToArray() : InputNames;
        var values = HasWeaponInput ? new[] { featureValue, mapValue, previousValue, intentValue, hiddenValue, anchorValue, weaponValue! } : new[] { featureValue, mapValue, previousValue, intentValue, hiddenValue, anchorValue };
        using var results = session.Run(runOptions, names, values, OutputNames);
        outputs.Bots = bots;
        Copy(results[0], ref outputs.YawLogits);
        Copy(results[1], ref outputs.PitchLogits);
        Copy(results[2], ref outputs.MoveLogits);
        Copy(results[3], ref outputs.ButtonLogits);
        Copy(results[4], ref outputs.IntentLogits);
        Copy(results[5], ref outputs.HiddenOut);
        outputs.InferenceMilliseconds = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    }

    private static void Copy(OrtValue value, ref float[] destination)
    {
        var span = value.GetTensorDataAsSpan<float>();
        if (destination.Length < span.Length) destination = new float[span.Length];
        span.CopyTo(destination);
    }

    public void Dispose()
    {
        session.Dispose();
        runOptions.Dispose();
    }
}
