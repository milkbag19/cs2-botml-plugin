namespace MilkNet.Runtime;

public struct Vector3d
{
    public double X, Y, Z;
    public Vector3d(double x, double y, double z) { X = x; Y = y; Z = z; }
    public static Vector3d operator -(Vector3d left, Vector3d right) => new(left.X - right.X, left.Y - right.Y, left.Z - right.Z);
    public double Length() => Math.Sqrt(X * X + Y * Y + Z * Z);
}

// Raw per-tick state of one player, read after tick t simulated (FEATURE-SPEC §2).
public sealed class PlayerSnapshot
{
    public int PlayerId;
    public int Team;
    public bool Alive;
    public Vector3d Origin;
    public Vector3d Velocity;
    public double Pitch;
    public double Yaw;
    public double Health;
    public double Armor;
    public bool HasHelmet;
    public double DuckAmount;
    public bool IsWalking;
    public bool IsAirborne;
    public bool IsScoped;
    public int ShotsFired;
    public int ItemDefinitionIndex = -1;
    public int ClipAmmo;
    public double FlashDuration;   // v2: seconds of flash left (own HUD)
    public double Money;           // v2
    public bool Spotted;           // v2: spotted on the opposing team's radar (m_bSpotted)

    public static double EyeHeight(double duckAmount) =>
        FeatureSpec.EyeHeightStanding - FeatureSpec.EyeHeightDuckDrop * Math.Clamp(duckAmount, 0.0, 1.0);

    public Vector3d Eye() => new(Origin.X, Origin.Y, Origin.Z + EyeHeight(DuckAmount));

    public Vector3d Chest()
    {
        var eye = Eye();
        return new Vector3d(eye.X, eye.Y, eye.Z - FeatureSpec.ChestBelowEye);
    }

    public Vector3d Knee() => new(Origin.X, Origin.Y, Origin.Z + FeatureSpec.KneeHeight);
}

public sealed class TickInput
{
    public int Tick;
    public PlayerSnapshot Own = new();
    public List<PlayerSnapshot> Others = new();
    public List<int> SpawnedIds = new();
    public bool OwnFired;
    public double OwnDamageTaken;
    public List<int> FiredIds = new();                                                       // v2: weapon_fire this tick
    public List<(int Attacker, int Victim, Vector3d Origin, bool Headshot)> Deaths = new();   // v2: player_death this tick
    public List<Vector3d> Smokes = new();                                                    // v2: active smoke centres
    public List<Vector3d> Fires = new();                                                     // v2: active molotov centres
    public List<int> HitsOnOwn = new();                                                      // v2.1: attackers of hits on own this tick
    public List<int> FiredSilencedIds = new();                                               // spec 8: weapon_fire with silenced = true this tick
}

public struct EnemySegment
{
    public int EnemyId;
    public bool IsHead;
    public Vector3d Start;
    public Vector3d End;
}

public struct RayRequest
{
    public Vector3d Origin;
    public Vector3d Direction;
}

// Scalar, stateful extractor for one bot: a C# port of pipeline/features.py FeatureExtractor.
// Two-phase per tick: TraceRequests() -> caller runs the traces -> Step().
public sealed class FeatureExtractor
{
    private readonly FeatureSpec spec;
    public bool FreeForAll { get; }
    private int? lastShotTick;
    private readonly List<(int Tick, double Amount)> damageEvents = new();
    private readonly Dictionary<int, int> visibleTicks = new();
    private readonly List<PlayerSnapshot> enemyBuffer = new();
    private readonly HashSet<int> enemyIdBuffer = new();
    private readonly List<int> staleIdBuffer = new();

    public FeatureExtractor(FeatureSpec spec, bool freeForAll)
    {
        this.spec = spec;
        FreeForAll = freeForAll;
    }

    public void Reset()
    {
        lastShotTick = null;
        damageEvents.Clear();
        visibleTicks.Clear();
    }

    public int VisibleTicksFor(int enemyId) => visibleTicks.TryGetValue(enemyId, out int count) ? count : 0;

    // Alive enemies sorted by player id ascending (the trace order).
    public List<PlayerSnapshot> Enemies(TickInput tickInput)
    {
        enemyBuffer.Clear();
        var own = tickInput.Own;
        foreach (var other in tickInput.Others)
            if (other.Alive && other.PlayerId != own.PlayerId && (FreeForAll || other.Team != own.Team))
                enemyBuffer.Add(other);
        enemyBuffer.Sort((first, second) => first.PlayerId.CompareTo(second.PlayerId));
        return enemyBuffer;
    }

    public static Vector3d RayDirection(double yawDegrees, int offsetIndex)
    {
        double angle = (yawDegrees + FeatureSpec.RayYawOffsetsDegrees[offsetIndex]) * Math.PI / 180.0;
        return new Vector3d(Math.Cos(angle), Math.Sin(angle), 0.0);
    }

    public void TraceRequests(TickInput tickInput, List<EnemySegment> segments, RayRequest[] rays)
    {
        segments.Clear();
        var own = tickInput.Own;
        var ownEye = own.Eye();
        foreach (var enemy in Enemies(tickInput))
        {
            segments.Add(new EnemySegment { EnemyId = enemy.PlayerId, IsHead = true, Start = ownEye, End = enemy.Eye() });
            segments.Add(new EnemySegment { EnemyId = enemy.PlayerId, IsHead = false, Start = ownEye, End = enemy.Chest() });
        }
        var knee = own.Knee();
        for (int offsetIndex = 0; offsetIndex < 8; offsetIndex++)
        {
            var direction = RayDirection(own.Yaw, offsetIndex);
            rays[offsetIndex] = new RayRequest { Origin = ownEye, Direction = direction };
            rays[8 + offsetIndex] = new RayRequest { Origin = knee, Direction = direction };
        }
    }

    public static double WrapDegrees(double angleDegrees)
    {
        double shifted = (angleDegrees + 180.0) % 360.0;
        if (shifted < 0) shifted += 360.0;
        return shifted - 180.0;
    }

    public static double HealthBucket(double health) =>
        Math.Ceiling(Math.Clamp(health, 0.0, FeatureSpec.HealthScale) / FeatureSpec.HealthBucketSize) /
        (FeatureSpec.HealthScale / FeatureSpec.HealthBucketSize);

    // enemyLos: enemy id -> (head clear, chest clear); rayHitDistances: 16 distances (>= 1024 when nothing is hit).
    // slotEnemyIds (length 3) receives the enemy id in each slot, or -1.
    public void Step(TickInput tickInput, IReadOnlyDictionary<int, (bool Head, bool Chest)> enemyLos, double[] rayHitDistances,
                     float[] features, int[]? slotEnemyIds = null)
    {
        var own = tickInput.Own;
        int tick = tickInput.Tick;
        if (tickInput.SpawnedIds.Contains(own.PlayerId)) Reset();
        foreach (int spawnedId in tickInput.SpawnedIds) visibleTicks.Remove(spawnedId);
        if (tickInput.OwnFired) lastShotTick = tick;
        if (tickInput.OwnDamageTaken > 0) damageEvents.Add((tick, tickInput.OwnDamageTaken));
        damageEvents.RemoveAll(entry => entry.Tick <= tick - FeatureSpec.DamageWindowTicks);

        var enemyList = Enemies(tickInput);
        enemyIdBuffer.Clear();
        foreach (var enemy in enemyList) enemyIdBuffer.Add(enemy.PlayerId);
        staleIdBuffer.Clear();
        foreach (int knownId in visibleTicks.Keys) if (!enemyIdBuffer.Contains(knownId)) staleIdBuffer.Add(knownId);
        foreach (int staleId in staleIdBuffer) visibleTicks.Remove(staleId);
        foreach (var enemy in enemyList)
        {
            var (headClear, chestClear) = enemyLos[enemy.PlayerId];
            visibleTicks[enemy.PlayerId] = headClear || chestClear ? VisibleTicksFor(enemy.PlayerId) + 1 : 0;
        }

        Array.Clear(features);
        double yawRadians = own.Yaw * Math.PI / 180.0;
        double forwardX = Math.Cos(yawRadians), forwardY = Math.Sin(yawRadians);
        double rightX = Math.Sin(yawRadians), rightY = -Math.Cos(yawRadians);
        var ownVelocity = own.Velocity;
        features[0] = (float)((ownVelocity.X * forwardX + ownVelocity.Y * forwardY) / FeatureSpec.VelocityScale);
        features[1] = (float)((ownVelocity.X * rightX + ownVelocity.Y * rightY) / FeatureSpec.VelocityScale);
        features[2] = (float)(ownVelocity.Z / FeatureSpec.VelocityScale);
        features[3] = (float)(Math.Sqrt(ownVelocity.X * ownVelocity.X + ownVelocity.Y * ownVelocity.Y) / FeatureSpec.VelocityScale);
        features[4] = (float)(own.Pitch / FeatureSpec.PitchScaleDegrees);
        features[5] = (float)Math.Sin(yawRadians);
        features[6] = (float)Math.Cos(yawRadians);
        features[7] = (float)(own.Health / FeatureSpec.HealthScale);
        features[8] = (float)(own.Armor / FeatureSpec.HealthScale);
        features[9] = own.HasHelmet ? 1f : 0f;
        features[10 + spec.WeaponClassIndex(own.ItemDefinitionIndex)] = 1f;
        int clipSize = spec.MaxClip(own.ItemDefinitionIndex);
        features[18] = clipSize > 0 ? (float)Math.Min((double)own.ClipAmmo / clipSize, 1.0) : 0f;
        features[19] = (float)Math.Clamp(own.DuckAmount, 0.0, 1.0);
        features[20] = own.IsWalking ? 1f : 0f;
        features[21] = own.IsAirborne ? 1f : 0f;
        features[22] = own.IsScoped ? 1f : 0f;
        int ticksSinceShot = lastShotTick == null ? FeatureSpec.ShotCapTicks : Math.Min(tick - lastShotTick.Value, FeatureSpec.ShotCapTicks);
        features[23] = (float)((double)ticksSinceShot / FeatureSpec.ShotCapTicks);
        features[24] = (float)((double)Math.Min(Math.Max(own.ShotsFired, 0), FeatureSpec.RecoilCapShots) / FeatureSpec.RecoilCapShots);
        double damageSum = 0;
        foreach (var entry in damageEvents) damageSum += entry.Amount;
        features[25] = (float)Math.Min(damageSum / FeatureSpec.DamageScale, 1.0);
        features[26] = (float)(own.Origin.X / FeatureSpec.PositionScale);
        features[27] = (float)(own.Origin.Y / FeatureSpec.PositionScale);
        features[28] = (float)(own.Origin.Z / FeatureSpec.PositionScale);

        var ownEye = own.Eye();
        // Sort by (3D eye distance, player id). enemyList is already sorted by id, so a stable sort keeps the tie-break.
        var byDistance = enemyList.Select(enemy => (Enemy: enemy, Distance: (enemy.Eye() - ownEye).Length()))
            .OrderBy(pair => pair.Distance).ThenBy(pair => pair.Enemy.PlayerId).ToList();
        if (slotEnemyIds != null) Array.Fill(slotEnemyIds, -1);
        for (int slot = 0; slot < Math.Min(FeatureSpec.EnemySlots, byDistance.Count); slot++)
        {
            var enemy = byDistance[slot].Enemy;
            if (slotEnemyIds != null) slotEnemyIds[slot] = enemy.PlayerId;
            int slotBase = FeatureSpec.OwnBlockSize + slot * FeatureSpec.EnemyBlockSize;
            var offset = enemy.Eye() - ownEye;
            double horizontalDistance = Math.Sqrt(offset.X * offset.X + offset.Y * offset.Y);
            double bearing = WrapDegrees(Math.Atan2(offset.Y, offset.X) * 180.0 / Math.PI - own.Yaw) * Math.PI / 180.0;
            double elevationHead = Math.Atan2(offset.Z, horizontalDistance) * 180.0 / Math.PI + own.Pitch;
            double elevationChest = Math.Atan2(offset.Z - FeatureSpec.ChestBelowEye, horizontalDistance) * 180.0 / Math.PI + own.Pitch;
            double relativeX = enemy.Velocity.X - ownVelocity.X, relativeY = enemy.Velocity.Y - ownVelocity.Y, relativeZ = enemy.Velocity.Z - ownVelocity.Z;
            double facing = WrapDegrees(Math.Atan2(-offset.Y, -offset.X) * 180.0 / Math.PI - enemy.Yaw) * Math.PI / 180.0;
            var (headClear, chestClear) = enemyLos[enemy.PlayerId];
            features[slotBase + FeatureSpec.SlotPresent] = 1f;
            features[slotBase + FeatureSpec.SlotBearingSin] = (float)Math.Sin(bearing);
            features[slotBase + FeatureSpec.SlotBearingCos] = (float)Math.Cos(bearing);
            features[slotBase + FeatureSpec.SlotElevationHead] = (float)Math.Clamp(elevationHead / FeatureSpec.ElevationScaleDegrees, -FeatureSpec.ElevationClip, FeatureSpec.ElevationClip);
            features[slotBase + FeatureSpec.SlotElevationChest] = (float)Math.Clamp(elevationChest / FeatureSpec.ElevationScaleDegrees, -FeatureSpec.ElevationClip, FeatureSpec.ElevationClip);
            features[slotBase + FeatureSpec.SlotDistance] = (float)Math.Min(offset.Length() / FeatureSpec.DistanceScale, FeatureSpec.DistanceClip);
            features[slotBase + FeatureSpec.SlotRelVelForward] = (float)((relativeX * forwardX + relativeY * forwardY) / FeatureSpec.VelocityScale);
            features[slotBase + FeatureSpec.SlotRelVelRight] = (float)((relativeX * rightX + relativeY * rightY) / FeatureSpec.VelocityScale);
            features[slotBase + FeatureSpec.SlotRelVelUp] = (float)(relativeZ / FeatureSpec.VelocityScale);
            features[slotBase + FeatureSpec.SlotLosHead] = headClear ? 1f : 0f;
            features[slotBase + FeatureSpec.SlotLosChest] = chestClear ? 1f : 0f;
            features[slotBase + FeatureSpec.SlotTimeVisible] = (float)((double)Math.Min(visibleTicks[enemy.PlayerId], FeatureSpec.VisibleCapTicks) / FeatureSpec.VisibleCapTicks);
            features[slotBase + FeatureSpec.SlotHealthBucket] = (float)HealthBucket(enemy.Health);
            features[slotBase + FeatureSpec.SlotFacingCos] = (float)Math.Cos(facing);
        }

        for (int rayIndex = 0; rayIndex < FeatureSpec.RayCount; rayIndex++)
            features[FeatureSpec.RayBlockStart + rayIndex] = (float)(Math.Min(rayHitDistances[rayIndex], FeatureSpec.RayMaxDistance) / FeatureSpec.RayMaxDistance);
    }

    // Shared trace rule: a segment is clear when nothing is hit before (length - tolerance).
    public static bool LosClear(double hitDistance, double segmentLength) => hitDistance >= segmentLength - FeatureSpec.LosToleranceUnits;
}
