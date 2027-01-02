namespace MilkNet.Runtime;

// Spec v3 (internal spec 7, generation 3): every input is a sense, egocentric, no world coordinates or map id.
// Same layout and arithmetic as pipeline/features_v3.py (golden: spec/golden/features_v3_golden.json):
//   [0, 191)    spec v2.4 strict perception, own yaw sin/cos (indices 5, 6) zeroed
//   [191, 194)  own acceleration (forward, right, up) per tick / VelocityScale
//   [194, 196)  crosshair on a visible enemy's head / body
//   [196, 227)  foveated depth vision (VisionV3), smoke clouds stop the rays
//   [227, 374)  egocentric radar 7 x 7 x (walkable, teammates, remembered or spotted enemies faded by age)
// Spec 8 (generation 3.2.0, Hearing = true, 438 floats; golden: spec/golden/features_v64_golden.json): the 374 spec-7 floats
// with own_pos_x/y/z (26-28) zeroed, followed by the H64 hearing block [374, 438) of HearingV64, quantised to u8 and
// de-quantised exactly as the training loader reads cache/packed_v3/hearing_v64.u8.
public sealed class FeatureExtractorV3
{
    public const int SpecVersion = 7;
    public const int BaseCount = FeatureExtractorV2.FeatureCountV24;
    public const int ProprioBase = BaseCount, CrosshairBase = ProprioBase + 3, VisionBase = CrosshairBase + 2;
    public const int VisionRays = 31, RadarBase = VisionBase + VisionRays;
    public const int RadarSize = 7, RadarChannels = 3;
    public const double RadarCellUnits = 320.0, CrosshairHeadDegrees = 1.5, CrosshairBodyDegrees = 3.0;
    public const int FeatureCount = RadarBase + RadarSize * RadarSize * RadarChannels;   // 374
    public const int SpecVersionHearing = 8;
    public const int HearingBase = FeatureCount, FeatureCountHearing = HearingBase + HearingV64.HearingCount;   // 438
    public const int MaxFeatureCount = FeatureCountHearing;   // buffer size for any spec 1-8 vector
    public static readonly int[] OwnPositionColumns = { 26, 27, 28 };

    public FeatureExtractorV2 Base { get; }
    public NavTables? Nav { get => Base.Nav; set => Base.Nav = value; }
    public bool FreeForAll => Base.FreeForAll;
    public bool Hearing => HearingBlock != null;
    public HearingV64? HearingBlock { get; }
    public int Count => Hearing ? FeatureCountHearing : FeatureCount;
    public readonly double[] LastHearingRaw = new double[HearingV64.HearingCount];        // spec 8: the 64 floats before quantisation
    public readonly byte[] LastHearingQuantised = new byte[HearingV64.HearingCount];     // spec 8: their u8 codes
    public long HearingStopwatchTicks { get; private set; }                              // spec 8: time spent in the hearing step
    private Func<int, bool>? isVisibleNow;
    private IReadOnlyDictionary<int, (bool Head, bool Chest)>? headLosSource;
    private Func<int, bool>? headLineOfSight;
    private Vector3d? previousVelocity;
    private readonly double[] directions = new double[VisionRays * 3];
    private readonly List<PlayerSnapshot> teammates = new();

    public FeatureExtractorV3(FeatureSpec spec, bool freeForAll, bool hearing = false)
    {
        if (VisionV3.RayCount != VisionRays) throw new InvalidOperationException("vision ray table changed");
        Base = new FeatureExtractorV2(spec, freeForAll, threatFeatures: true, navFeatures: true) { StrictPerception = true };
        if (hearing) HearingBlock = new HearingV64(spec, freeForAll);
    }

    public void Reset()
    {
        Base.Reset();
        HearingBlock?.Reset();
        previousVelocity = null;
    }

    // Spec 8: emitter ids whose eye-to-eye occlusion Step will read this tick (audible emitters only; none without hearing).
    public void HearingTraceRequests(TickInput tickInput, List<int> emitters)
    {
        if (HearingBlock != null) HearingBlock.TraceRequests(tickInput, emitters);
        else emitters.Clear();
    }

    // visionDistances: raw world-geometry hit distances per VisionV3 ray (SolidBrushOnly; smoke is applied here).
    // soundLos (spec 8): emitter id -> eye-to-eye segment clear, read only for HearingTraceRequests(tickInput); null = the head
    // LOS answers in enemyLos (the offline rule: occlusion = not los_head).
    public void Step(TickInput tickInput, IReadOnlyDictionary<int, (bool Head, bool Chest)> enemyLos, double[] rayHitDistances,
                     double[] visionDistances, float[] features, Func<int, bool>? soundLos = null)
    {
        var own = tickInput.Own;
        Base.Step(tickInput, enemyLos, rayHitDistances, features);
        features[5] = features[6] = 0f;
        features.AsSpan(BaseCount, FeatureCount - BaseCount).Clear();
        double yaw = own.Yaw * Math.PI / 180.0;
        double forwardX = Math.Cos(yaw), forwardY = Math.Sin(yaw), rightX = Math.Sin(yaw), rightY = -Math.Cos(yaw);
        if (previousVelocity is Vector3d previous && !tickInput.SpawnedIds.Contains(own.PlayerId))
        {
            double accelerationX = own.Velocity.X - previous.X, accelerationY = own.Velocity.Y - previous.Y, accelerationZ = own.Velocity.Z - previous.Z;
            features[ProprioBase] = (float)((accelerationX * forwardX + accelerationY * forwardY + accelerationZ * 0.0) / FeatureSpec.VelocityScale);
            features[ProprioBase + 1] = (float)((accelerationX * rightX + accelerationY * rightY + accelerationZ * 0.0) / FeatureSpec.VelocityScale);
            features[ProprioBase + 2] = (float)(accelerationZ / FeatureSpec.VelocityScale);
        }
        previousVelocity = own.Velocity;
        CrosshairSense(features);
        VisionV3.RayDirections(own.Yaw, own.Pitch, directions);
        var eye = own.Eye();
        for (int ray = 0; ray < VisionRays; ray++)
        {
            double distance = SmokeLimited(visionDistances[ray], eye, directions[ray * 3], directions[ray * 3 + 1], directions[ray * 3 + 2], tickInput.Smokes);
            features[VisionBase + ray] = (float)VisionV3.DepthFeature(distance);
        }
        teammates.Clear();
        if (!Base.FreeForAll)
            foreach (var other in tickInput.Others)
                if (other.Alive && other.PlayerId != own.PlayerId && other.Team == own.Team) teammates.Add(other);
        Radar(own, forwardX, forwardY, rightX, rightY, tickInput.Tick, features);
        if (HearingBlock == null) return;
        long hearingStart = System.Diagnostics.Stopwatch.GetTimestamp();
        foreach (int column in OwnPositionColumns) features[column] = 0f;   // spec 8: no world coordinates (decision D9)
        isVisibleNow ??= Base.IsVisibleNow;
        if (soundLos == null)
        {
            headLosSource = enemyLos;
            headLineOfSight ??= emitter => headLosSource!.TryGetValue(emitter, out var los) && los.Head;
        }
        HearingBlock.Step(tickInput, soundLos ?? headLineOfSight!, isVisibleNow, LastHearingRaw);
        for (int column = 0; column < HearingV64.HearingCount; column++)
        {
            byte quantised = HearingV64.Quantise(column, LastHearingRaw[column]);
            LastHearingQuantised[column] = quantised;
            features[HearingBase + column] = HearingV64.Dequantise(column, quantised);
        }
        HearingStopwatchTicks += System.Diagnostics.Stopwatch.GetTimestamp() - hearingStart;
    }

    private static void CrosshairSense(float[] features)
    {
        double onHead = 0, onBody = 0;
        for (int slot = 0; slot < FeatureExtractorV2.EnemySlots; slot++)
        {
            int offset = FeatureExtractorV2.OwnBlockSize + slot * FeatureExtractorV2.EnemyBlockSize;
            if (features[offset + 1] < 0.5f) continue;
            double bearing = Math.Abs(Math.Atan2(features[offset + 2], features[offset + 3]) * 180.0 / Math.PI);
            double headElevation = features[offset + 4] * FeatureSpec.ElevationScaleDegrees;
            double chestElevation = features[offset + 5] * FeatureSpec.ElevationScaleDegrees;
            if (bearing <= CrosshairHeadDegrees && Math.Abs(headElevation) <= CrosshairHeadDegrees) onHead = 1;
            if (bearing <= CrosshairBodyDegrees && Math.Min(headElevation, chestElevation) - CrosshairBodyDegrees <= 0
                && 0 <= Math.Max(headElevation, chestElevation) + CrosshairBodyDegrees) onBody = 1;
        }
        features[CrosshairBase] = (float)onHead;
        features[CrosshairBase + 1] = (float)onBody;
    }

    public static double SmokeLimited(double distance, Vector3d eye, double directionX, double directionY, double directionZ, IReadOnlyList<Vector3d> smokes)
    {
        double radiusSquared = FeatureExtractorV2.SmokeRadiusUnits * FeatureExtractorV2.SmokeRadiusUnits;
        foreach (var centre in smokes)
        {
            double toX = centre.X - eye.X, toY = centre.Y - eye.Y, toZ = centre.Z - eye.Z;
            double along = directionX * toX + directionY * toY + directionZ * toZ;
            double closestSquared = (toX * toX + toY * toY + toZ * toZ) - along * along;
            if (!(along > 0 && closestSquared < radiusSquared)) continue;
            double entry = Math.Max(along - Math.Sqrt(Math.Max(radiusSquared - closestSquared, 0.0)), 0.0);
            if (entry < distance) distance = entry;
        }
        return distance;
    }

    private void Radar(PlayerSnapshot own, double forwardX, double forwardY, double rightX, double rightY, int tick, float[] features)
    {
        const int half = RadarSize / 2;
        var nav = Base.Nav;
        if (nav != null)
            for (int row = 0; row < RadarSize; row++)
                for (int column = 0; column < RadarSize; column++)
                {
                    double pointX = own.Origin.X + forwardX * (row - half) * RadarCellUnits + rightX * (column - half) * RadarCellUnits;
                    double pointY = own.Origin.Y + forwardY * (row - half) * RadarCellUnits + rightY * (column - half) * RadarCellUnits;
                    int cellX = (int)Math.Floor((pointX - (double)(float)nav.OriginX) / (double)(float)nav.Cell);
                    int cellY = (int)Math.Floor((pointY - (double)(float)nav.OriginY) / (double)(float)nav.Cell);
                    if (nav.Walkable(cellX, cellY)) features[RadarIndex(row, column, 0)] = 1f;
                }
        foreach (var mate in teammates)
            if (Place(own, mate.Origin, forwardX, forwardY, rightX, rightY, out int row, out int column))
            {
                int index = RadarIndex(row, column, 1);
                features[index] = (float)Math.Min(features[index] + 0.5, 1.0);
            }
        foreach (var (eye, seenTick, _) in Base.RememberedEnemies)
            if (Place(own, eye, forwardX, forwardY, rightX, rightY, out int row, out int column))
            {
                int index = RadarIndex(row, column, 2);
                double faded = 1.0 - (double)Math.Min(tick - seenTick, FeatureExtractorV2.MemoryTicks) / FeatureExtractorV2.MemoryTicks;
                features[index] = (float)Math.Max(features[index], faded);
            }
    }

    private static int RadarIndex(int row, int column, int channel) => RadarBase + (row * RadarSize + column) * RadarChannels + channel;

    private static bool Place(PlayerSnapshot own, Vector3d position, double forwardX, double forwardY, double rightX, double rightY, out int row, out int column)
    {
        double relativeX = position.X - own.Origin.X, relativeY = position.Y - own.Origin.Y;
        row = (int)Math.Round((relativeX * forwardX + relativeY * forwardY) / RadarCellUnits, MidpointRounding.ToEven) + RadarSize / 2;
        column = (int)Math.Round((relativeX * rightX + relativeY * rightY) / RadarCellUnits, MidpointRounding.ToEven) + RadarSize / 2;
        return row >= 0 && row < RadarSize && column >= 0 && column < RadarSize;
    }
}
