using System.Text.Json;

namespace MilkNet.Runtime;

// One tier's inference-time degradation parameters (model/tiers_v1.json, docs/TIERS.md §4).
public sealed class TierParameters
{
    public string Name = "pro";
    public int ReactionDelayTicks;
    public double CrosshairOffsetVerticalMeanUnits;
    public double CrosshairOffsetVerticalSdUnits;
    public double CrosshairOffsetHorizontalSdUnits;
    public double TemperatureYaw = 1, TemperaturePitch = 1, TemperatureMove = 1, TemperatureButtons = 1, TemperatureIntent = 1;
    public double MaxYawDegreesPerTick = 180, MaxPitchDegreesPerTick = 90;
    public double AimNoiseFloorDegrees, AimNoiseProportional, AimSmoothing;
    public double SprayOverholdProbability;
    public int SprayOverholdTicks;
    public int SprayOverholdMinRunTicks = 3;
    public double CounterStrafeSuccess = 1;
    public int CounterStrafeFailTicks;
    public double AimAnchorScale = 1;        // v2: ONNX input anchor_scale (anchored-aim sharpness multiplier)
    public double MoveIdleLogitOffset;       // v2: subtracted from the "no move key" logit before the temperature
    public double AimSmoothingIdle = -1;     // v2: aim smoothing while no enemy is visible in view (-1 = AimSmoothing)
    public double IntentOnLogitOffset;       // v2: added to the engage switch-on logit while an enemy is visible in view
    public double IntentOffLogitOffset;      // v2: added to the engage switch-off logit while an enemy is visible in view

    public TierParameters Clone() => (TierParameters)MemberwiseClone();

    public static Dictionary<string, TierParameters> LoadTable(string path, out string version)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        var root = document.RootElement;
        version = root.GetProperty("version").GetString() ?? "?";
        if (root.GetProperty("tick_uniforms").GetInt32() != TierRuntime.TickUniforms ||
            root.GetProperty("life_uniforms").GetInt32() != TierRuntime.LifeUniforms)
            throw new InvalidDataException("tier table uniform block sizes differ from the runtime");
        var table = new Dictionary<string, TierParameters>();
        foreach (var tier in root.GetProperty("tiers").EnumerateArray())
        {
            double Number(string key) => tier.GetProperty(key).GetDouble();
            int Integer(string key) => tier.GetProperty(key).GetInt32();
            var parameters = new TierParameters
            {
                Name = tier.GetProperty("name").GetString()!,
                ReactionDelayTicks = Integer("reaction_delay_ticks"),
                CrosshairOffsetVerticalMeanUnits = Number("crosshair_offset_vertical_mean_units"),
                CrosshairOffsetVerticalSdUnits = Number("crosshair_offset_vertical_sd_units"),
                CrosshairOffsetHorizontalSdUnits = Number("crosshair_offset_horizontal_sd_units"),
                TemperatureYaw = Number("temperature_yaw"),
                TemperaturePitch = Number("temperature_pitch"),
                TemperatureMove = Number("temperature_move"),
                TemperatureButtons = Number("temperature_buttons"),
                TemperatureIntent = Number("temperature_intent"),
                MaxYawDegreesPerTick = Number("max_yaw_degrees_per_tick"),
                MaxPitchDegreesPerTick = Number("max_pitch_degrees_per_tick"),
                AimNoiseFloorDegrees = Number("aim_noise_floor_degrees"),
                AimNoiseProportional = Number("aim_noise_proportional"),
                AimSmoothing = Number("aim_smoothing"),
                SprayOverholdProbability = Number("spray_overhold_probability"),
                SprayOverholdTicks = Integer("spray_overhold_ticks"),
                SprayOverholdMinRunTicks = Integer("spray_overhold_min_run_ticks"),
                CounterStrafeSuccess = Number("counter_strafe_success"),
                CounterStrafeFailTicks = Integer("counter_strafe_fail_ticks"),
                AimAnchorScale = Number("aim_anchor_scale"),
                MoveIdleLogitOffset = Number("move_idle_logit_offset"),
                AimSmoothingIdle = tier.TryGetProperty("aim_smoothing_idle", out var idleSmoothing) ? idleSmoothing.GetDouble() : -1,
                IntentOnLogitOffset = tier.TryGetProperty("intent_on_logit_offset", out var intentOffset) ? intentOffset.GetDouble() : 0,
                IntentOffLogitOffset = tier.TryGetProperty("intent_off_logit_offset", out var intentOffOffset) ? intentOffOffset.GetDouble() : 0,
            };
            table[parameters.Name] = parameters;
        }
        foreach (string required in new[] { "pro", "25k", "20k", "avg" })
            if (!table.ContainsKey(required)) throw new InvalidDataException($"tier table lacks {required}");
        return table;
    }
}

public static class AngleBins
{
    public static (double[] Yaw, double[] Pitch) Load(string path)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        double[] Centers(string head) => document.RootElement.GetProperty(head).GetProperty("centers").EnumerateArray().Select(value => value.GetDouble()).ToArray();
        return (Centers("yaw"), Centers("pitch"));
    }
}

public struct TierAction
{
    public int YawBin, PitchBin, ModelMoveClass, MoveClass;
    public double DeltaYaw, DeltaPitch;
    public bool Fire, Jump, Crouch, Walk, Attack2, Reload;
    public bool ModelFire;
    public double IntentNext;
}

// Tier state of one bot plus the per-tick perceive/act steps: a scalar port of learn/tiers.py (docs/TIERS.md §3).
public sealed class TierRuntime
{
    public const int TickUniforms = 14;
    public const int LifeUniforms = 2;
    private const double UniformFloor = 1e-12;
    public const int YawBins = 61, PitchBins = 31, MoveClasses = 9, Buttons = 6;

    public TierParameters Parameters { get; }
    private readonly double[] yawCenters;
    private readonly double[] pitchCenters;

    public double PreviousYaw, PreviousPitch;
    public int FireRunTicks, OverholdRemaining;
    public int PreviousMoveClass = 4, StrafeHoldRemaining, HeldMoveClass = 4;
    public double OffsetVerticalUnits, OffsetHorizontalUnits;
    public double Intent;
    public int AppliedMoveClass = 4;
    public bool AppliedCrouch, AppliedWalk;
    public bool EnemyInView;   // set by Perceive from the perceived features (learn/tiers.py enemy_in_view)
    public int SpecVersion = 1; // 2: FEATURE-SPEC v2 vectors (perception degradations are not ported, features pass through)

    private readonly double[] scratch = new double[64];
    private readonly double[] adjustedMoveLogits = new double[MoveClasses];

    public TierRuntime(TierParameters parameters, double[] yawCenters, double[] pitchCenters)
    {
        if (yawCenters.Length != YawBins || pitchCenters.Length != PitchBins)
            throw new InvalidDataException($"bins: yaw {yawCenters.Length}, pitch {pitchCenters.Length}");
        Parameters = parameters;
        this.yawCenters = yawCenters;
        this.pitchCenters = pitchCenters;
    }

    public static (double First, double Second) BoxMuller(double firstUniform, double secondUniform)
    {
        double radius = Math.Sqrt(-2.0 * Math.Log(Math.Max(firstUniform, UniformFloor)));
        double angle = 2.0 * Math.PI * secondUniform;
        return (radius * Math.Cos(angle), radius * Math.Sin(angle));
    }

    public static double Sigmoid(double value) => 1.0 / (1.0 + Math.Exp(-value));

    // Spawn (and death): clear state and draw this life's crosshair offset from L[0], L[1].
    public void Reset(double lifeUniform0, double lifeUniform1)
    {
        var (verticalNormal, horizontalNormal) = BoxMuller(lifeUniform0, lifeUniform1);
        OffsetVerticalUnits = Parameters.CrosshairOffsetVerticalMeanUnits + Parameters.CrosshairOffsetVerticalSdUnits * verticalNormal;
        OffsetHorizontalUnits = Parameters.CrosshairOffsetHorizontalSdUnits * horizontalNormal;
        PreviousYaw = PreviousPitch = 0;
        FireRunTicks = OverholdRemaining = 0;
        PreviousMoveClass = 4;
        StrafeHoldRemaining = 0;
        HeldMoveClass = 4;
        Intent = 0;
        AppliedMoveClass = 4;
        AppliedCrouch = AppliedWalk = false;
    }

    // v2 ONNX input previous_action for this bot (17 floats, learn.model.encode_previous_action layout): the held keys
    // applied on the last tick. The graph reads only the move one-hot (2-10), crouch (13) and walk (14).
    public void FillPreviousAction(Span<float> destination)
    {
        destination.Clear();
        destination[2 + AppliedMoveClass] = 1f;
        destination[13] = AppliedCrouch ? 1f : 0f;
        destination[14] = AppliedWalk ? 1f : 0f;
    }

    // Step 2: reaction delay, then the per-life crosshair offset. Reads raw features, writes perceived (both length 87).
    public void Perceive(ReadOnlySpan<double> features, Span<double> perceived)
    {
        if (SpecVersion >= 2)
        {
            for (int index = 0; index < Math.Min(features.Length, perceived.Length); index++) perceived[index] = features[index];
            EnemyInView = false;
            for (int slot = 0; slot < FeatureExtractorV2.EnemySlots; slot++)
                if (features[FeatureExtractorV2.OwnBlockSize + slot * FeatureExtractorV2.EnemyBlockSize + FeatureExtractorV2.SlotVisible] > 0.5) EnemyInView = true;
            return;
        }
        PerceiveFeatures(features, perceived);
        EnemyInView = ComputeEnemyInView(perceived);
    }

    public bool PerceptionPortedTo(int specVersion) =>
        specVersion < 2 || (Parameters.ReactionDelayTicks == 0 && Parameters.CrosshairOffsetVerticalMeanUnits == 0 &&
                             Parameters.CrosshairOffsetVerticalSdUnits == 0 && Parameters.CrosshairOffsetHorizontalSdUnits == 0);

    // learn/tiers.py enemy_in_view: a present slot with head or chest LOS whose head is inside the view frustum.
    public static bool ComputeEnemyInView(ReadOnlySpan<double> perceived)
    {
        for (int slot = 0; slot < FeatureSpec.EnemySlots; slot++)
        {
            int slotBase = FeatureSpec.OwnBlockSize + slot * FeatureSpec.EnemyBlockSize;
            if (!(perceived[slotBase + FeatureSpec.SlotPresent] > 0.5)) continue;
            if (!(perceived[slotBase + FeatureSpec.SlotLosHead] > 0.5 || perceived[slotBase + FeatureSpec.SlotLosChest] > 0.5)) continue;
            double bearing = Math.Atan2(perceived[slotBase + FeatureSpec.SlotBearingSin], perceived[slotBase + FeatureSpec.SlotBearingCos]) * 180.0 / Math.PI;
            double elevation = perceived[slotBase + FeatureSpec.SlotElevationHead] * FeatureSpec.ElevationScaleDegrees;
            if (Math.Abs(bearing) <= FeatureSpec.FovHalfHorizontalDegrees && Math.Abs(elevation) <= FeatureSpec.FovHalfVerticalDegrees) return true;
        }
        return false;
    }

    private void PerceiveFeatures(ReadOnlySpan<double> features, Span<double> perceived)
    {
        for (int index = 0; index < FeatureSpec.FeatureCount; index++) perceived[index] = features[index];
        int delay = Parameters.ReactionDelayTicks;
        if (delay > 0)
        {
            for (int slot = 0; slot < FeatureSpec.EnemySlots; slot++)
            {
                int slotBase = FeatureSpec.OwnBlockSize + slot * FeatureSpec.EnemyBlockSize;
                double counter = Math.Round(features[slotBase + FeatureSpec.SlotTimeVisible] * (double)FeatureSpec.VisibleCapTicks, MidpointRounding.ToEven);
                if (counter <= delay)
                {
                    perceived[slotBase + FeatureSpec.SlotTimeVisible] = 0.0;
                    perceived[slotBase + FeatureSpec.SlotLosHead] = 0.0;
                    perceived[slotBase + FeatureSpec.SlotLosChest] = 0.0;
                }
                else perceived[slotBase + FeatureSpec.SlotTimeVisible] = (counter - delay) / FeatureSpec.VisibleCapTicks;
            }
        }
        if (OffsetVerticalUnits == 0 && OffsetHorizontalUnits == 0) return;
        for (int slot = 0; slot < FeatureSpec.EnemySlots; slot++)
        {
            int slotBase = FeatureSpec.OwnBlockSize + slot * FeatureSpec.EnemyBlockSize;
            if (!(perceived[slotBase + FeatureSpec.SlotPresent] > 0.5)) continue;
            double distanceUnits = Math.Max(perceived[slotBase + FeatureSpec.SlotDistance] * FeatureSpec.DistanceScale, 64.0);
            double verticalDegrees = Math.Atan2(OffsetVerticalUnits, distanceUnits) * 180.0 / Math.PI;
            double horizontalDegrees = Math.Atan2(OffsetHorizontalUnits, distanceUnits) * 180.0 / Math.PI;
            foreach (int field in new[] { FeatureSpec.SlotElevationHead, FeatureSpec.SlotElevationChest })
                perceived[slotBase + field] = Math.Clamp(perceived[slotBase + field] + verticalDegrees / FeatureSpec.ElevationScaleDegrees,
                    -FeatureSpec.ElevationClip, FeatureSpec.ElevationClip);
            double bearingDegrees = Math.Atan2(perceived[slotBase + FeatureSpec.SlotBearingSin], perceived[slotBase + FeatureSpec.SlotBearingCos]) * 180.0 / Math.PI;
            double shiftedBearing = (bearingDegrees + horizontalDegrees) * Math.PI / 180.0;
            perceived[slotBase + FeatureSpec.SlotBearingSin] = Math.Sin(shiftedBearing);
            perceived[slotBase + FeatureSpec.SlotBearingCos] = Math.Cos(shiftedBearing);
        }
    }

    // Softmax of (logits / temperature) with bins whose |centre| exceeds the cap masked out, then inverse-CDF sampling.
    private int SampleHead(ReadOnlySpan<double> logits, double temperature, double[]? centers, double maximumMagnitude, double uniform)
    {
        int count = logits.Length;
        Span<double> values = scratch.AsSpan(0, count);
        double maximum = double.NegativeInfinity;
        for (int index = 0; index < count; index++)
        {
            bool allowed = centers == null || Math.Abs(centers[index]) <= maximumMagnitude;
            values[index] = allowed ? logits[index] / temperature : double.NegativeInfinity;
            if (values[index] > maximum) maximum = values[index];
        }
        double sum = 0;
        for (int index = 0; index < count; index++)
        {
            values[index] = Math.Exp(values[index] - maximum);
            sum += values[index];
        }
        int chosen = 0;
        double running = 0;
        for (int index = 0; index < count; index++)
        {
            running += values[index] / sum;
            if (running <= uniform) chosen++;
        }
        return Math.Min(chosen, count - 1);
    }

    // Steps 4-8 for one bot. uniforms: 14 values in [0, 1).
    public TierAction Act(ReadOnlySpan<double> yawLogits, ReadOnlySpan<double> pitchLogits, ReadOnlySpan<double> moveLogits,
                          ReadOnlySpan<double> buttonLogits, ReadOnlySpan<double> intentLogits, ReadOnlySpan<double> uniforms)
    {
        var parameters = Parameters;
        var action = new TierAction();
        action.YawBin = SampleHead(yawLogits, parameters.TemperatureYaw, yawCenters, parameters.MaxYawDegreesPerTick, uniforms[0]);
        action.PitchBin = SampleHead(pitchLogits, parameters.TemperaturePitch, pitchCenters, parameters.MaxPitchDegreesPerTick, uniforms[1]);
        for (int moveClass = 0; moveClass < MoveClasses; moveClass++) adjustedMoveLogits[moveClass] = moveLogits[moveClass];
        adjustedMoveLogits[4] -= parameters.MoveIdleLogitOffset;
        int modelMoveClass = SampleHead(adjustedMoveLogits, parameters.TemperatureMove, null, 0, uniforms[2]);
        Span<bool> buttons = stackalloc bool[Buttons];
        for (int button = 0; button < Buttons; button++)
            buttons[button] = uniforms[3 + button] < Sigmoid(buttonLogits[button] / parameters.TemperatureButtons);

        double yawDelta = yawCenters[action.YawBin];
        double pitchDelta = pitchCenters[action.PitchBin];
        var (yawNormal, pitchNormal) = BoxMuller(uniforms[9], uniforms[10]);
        yawDelta += (parameters.AimNoiseFloorDegrees + parameters.AimNoiseProportional * Math.Abs(yawDelta)) * yawNormal;
        pitchDelta += (parameters.AimNoiseFloorDegrees + parameters.AimNoiseProportional * Math.Abs(pitchDelta)) * pitchNormal;
        bool idleActive = parameters.AimSmoothingIdle >= 0 && !EnemyInView;
        double smoothing = idleActive ? parameters.AimSmoothingIdle : parameters.AimSmoothing;
        // idle smoothing keeps a still mouse still: a sampled zero bin stays exactly zero
        double yawSmoothing = idleActive && yawCenters[action.YawBin] == 0.0 ? 0.0 : smoothing;
        double pitchSmoothing = idleActive && pitchCenters[action.PitchBin] == 0.0 ? 0.0 : smoothing;
        yawDelta = (1.0 - yawSmoothing) * yawDelta + yawSmoothing * PreviousYaw;
        pitchDelta = (1.0 - pitchSmoothing) * pitchDelta + pitchSmoothing * PreviousPitch;
        yawDelta = Math.Clamp(yawDelta, -parameters.MaxYawDegreesPerTick, parameters.MaxYawDegreesPerTick);
        pitchDelta = Math.Clamp(pitchDelta, -parameters.MaxPitchDegreesPerTick, parameters.MaxPitchDegreesPerTick);
        PreviousYaw = yawDelta;
        PreviousPitch = pitchDelta;
        action.DeltaYaw = yawDelta;
        action.DeltaPitch = pitchDelta;

        bool modelFire = buttons[0];
        bool released = !modelFire && FireRunTicks >= parameters.SprayOverholdMinRunTicks;
        if (released && uniforms[11] < parameters.SprayOverholdProbability) OverholdRemaining = parameters.SprayOverholdTicks;
        FireRunTicks = modelFire ? FireRunTicks + 1 : 0;
        bool overholding = !modelFire && OverholdRemaining > 0;
        bool appliedFire = modelFire || overholding;
        if (overholding) OverholdRemaining--;
        else if (modelFire) OverholdRemaining = 0;

        int previousForward = PreviousMoveClass / 3 - 1, previousLeft = PreviousMoveClass % 3 - 1;
        int newForward = modelMoveClass / 3 - 1, newLeft = modelMoveClass % 3 - 1;
        bool stopping = PreviousMoveClass != 4 && (modelMoveClass == 4
                                                   || (previousForward != 0 && newForward == -previousForward)
                                                   || (previousLeft != 0 && newLeft == -previousLeft));
        bool holding = StrafeHoldRemaining > 0;
        if (!holding && stopping && uniforms[12] >= parameters.CounterStrafeSuccess && parameters.CounterStrafeFailTicks > 0)
        {
            HeldMoveClass = PreviousMoveClass;
            StrafeHoldRemaining = parameters.CounterStrafeFailTicks;
        }
        bool inHold = StrafeHoldRemaining > 0;
        int appliedMoveClass = inHold ? HeldMoveClass : modelMoveClass;
        StrafeHoldRemaining = inHold ? StrafeHoldRemaining - 1 : 0;
        PreviousMoveClass = modelMoveClass;

        double switchOn = Sigmoid((intentLogits[0] + (EnemyInView ? parameters.IntentOnLogitOffset : 0.0)) / parameters.TemperatureIntent);
        double switchOff = Sigmoid((intentLogits[1] + (EnemyInView ? parameters.IntentOffLogitOffset : 0.0)) / parameters.TemperatureIntent);
        Intent = Intent > 0.5 ? (uniforms[13] >= switchOff ? 1.0 : 0.0) : (uniforms[13] < switchOn ? 1.0 : 0.0);

        AppliedMoveClass = appliedMoveClass;
        AppliedCrouch = buttons[2];
        AppliedWalk = buttons[3];

        action.ModelMoveClass = modelMoveClass;
        action.MoveClass = appliedMoveClass;
        action.ModelFire = modelFire;
        action.Fire = appliedFire;
        action.Jump = buttons[1];
        action.Crouch = buttons[2];
        action.Walk = buttons[3];
        action.Attack2 = buttons[4];
        action.Reload = buttons[5];
        action.IntentNext = Intent;
        return action;
    }
}
