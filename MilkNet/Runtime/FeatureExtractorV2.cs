namespace MilkNet.Runtime;

// FEATURE-SPEC v2 (docs/FEATURE-SPEC-v2.md): a scalar port of pipeline/features_v2.py FeatureExtractorV2.
// Only what a human perceives: enemy slots are live only while visible on screen (LOS, frustum, no smoke), otherwise
// the last-seen or radar-spotted position with its age; sounds in 8 sectors; teammates; kill feed; smoke/fire; HUD.
public sealed class FeatureExtractorV2
{
    public const int SpecVersion = 2;
    public const int FeatureCount = 151;
    public const int EnemySlots = 3, TeammateSlots = 2, KillFeedSlots = 2, SoundSectors = 8, SoundChannels = 3;
    public const int OwnBlockSize = 31, EnemyBlockSize = 16;
    public const int SoundBase = OwnBlockSize + EnemySlots * EnemyBlockSize;            // 79
    public const int MateBase = SoundBase + SoundChannels * SoundSectors;               // 103
    public const int AliveTeammatesIndex = MateBase + TeammateSlots * 5;                // 113
    public const int AliveEnemiesIndex = AliveTeammatesIndex + 1;
    public const int KillBase = AliveEnemiesIndex + 1;                                  // 115
    public const int UtilityBase = KillBase + KillFeedSlots * 6;                        // 127
    public const int RayBase = UtilityBase + 8;                                         // 135
    public const int SoundMemoryTicks = 64, MemoryTicks = 512, KillFeedTicks = 512;
    // spec v2.1: threat directions appended after the rays (damage indicator for the last 2 hits, newest unseen sound)
    public const int FeatureCountV21 = FeatureCount + 13, HitSlots = 2, HitIndicatorTicks = 128;
    public const int FeatureCountV24 = FeatureCount + 27 + 13;   // spec v2.4: v2.3 followed by the v2.1 threat block
    public int ThreatBase => NavFeatures ? FeatureCount + 27 : FeatureCount;
    public const int FeatureCountV23 = FeatureCount + 27, NavBase = FeatureCount;   // spec v2.3: navigation + known angles
    public NavTables? Nav { get; set; }   // spec v2.3 tables of the current map (null: the block stays zero)
    public bool NavFeatures { get; }
    public const double FootstepMinSpeed = 135.0, SmokeRadiusUnits = 144.0, UtilityRangeUnits = 2048.0;
    public const double FlashScaleSeconds = 5.0, MoneyScale = 16000.0, AliveTeammateScale = 4.0, AliveEnemyScale = 10.0;
    public static readonly double[] SoundRangeUnits = { 1100.0, 2500.0, 800.0 };   // footstep, gunshot, other
    public const int OwnFlashIndex = 29, OwnMoneyIndex = 30;
    // enemy slot offsets
    public const int SlotPresent = 0, SlotVisible = 1, SlotBearingSin = 2, SlotBearingCos = 3, SlotElevationHead = 4, SlotElevationChest = 5,
        SlotDistance = 6, SlotRelVelForward = 7, SlotRelVelRight = 8, SlotRelVelUp = 9, SlotLosHead = 10, SlotLosChest = 11,
        SlotTimeVisible = 12, SlotTimeSinceSeen = 13, SlotFromRadar = 14, SlotFacingCos = 15;

    private readonly FeatureSpec spec;
    public bool FreeForAll { get; }
    public bool ThreatFeatures { get; }
    // spec v2.4: no hidden-player information (sounds stored only when audible at emission, no enemy kill-feed positions)
    public bool StrictPerception { get; init; }
    // hearing-radius cap in units (0 = natural ranges): sounds farther than the cap are dropped (only removes information;
    // loudness keeps the natural range so the inputs stay in the trained distribution). milknet_hear_radius[_dm].
    public double HearRadiusCap { get; set; }
    public long SoundsStored { get; private set; }   // telemetry: sounds stored (heard) by this extractor
    private bool WithinCap(double distance) => HearRadiusCap <= 0 || distance < HearRadiusCap;
    // perceived-volume threshold (0 = off; milknet_hear_min_volume_dm): volume = base loudness of the sound type x (1 - distance /
    // natural range). Base: AWP 1.3, rifles/SMGs/heavy 1.0, pistols 0.8, suppressed M4A1-S/USP-S 0.35, footsteps 1.0 (1100 u range),
    // jump/land/reload/switch 0.6 (800 u). Wall occlusion is not modelled yet (needs a trace per sound).
    public double HearMinVolume { get; set; }
    public static double BaseLoudness(int channel, int itemDefinitionIndex) => channel switch
    {
        0 => 1.0,
        2 => 0.6,
        _ => itemDefinitionIndex switch { 9 => 1.3, 60 or 61 => 0.35, 1 or 2 or 3 or 4 or 30 or 32 or 36 or 63 or 64 => 0.8, _ => 1.0 },
    };
    public static double PerceivedVolume(int channel, int itemDefinitionIndex, double distance) =>
        BaseLoudness(channel, itemDefinitionIndex) * Math.Max(0.0, 1.0 - distance / SoundRangeUnits[channel]);
    private readonly List<(int Tick, Vector3d AttackerEye)> hits = new();
    private int? lastShotTick;
    private readonly List<(int Tick, double Amount)> damageEvents = new();
    private readonly Dictionary<int, int> visibleTicks = new();
    private readonly Dictionary<int, (Vector3d Eye, int Tick, bool FromRadar)> memory = new();
    public IEnumerable<(Vector3d Eye, int Tick, bool FromRadar)> RememberedEnemies => memory.Values;   // spec v3 radar (own sightings + radar spotted only)
    public bool IsVisibleNow(int enemyId) => visible.TryGetValue(enemyId, out var state) && state.Visible;   // spec 8 hearing: enemies visible on screen at the last Step
    private readonly Dictionary<int, (bool Airborne, int Clip, int Item)> previousState = new();
    private readonly Dictionary<(int Emitter, int Channel), (int Tick, Vector3d Origin)> sounds = new();
    private readonly List<(int Tick, bool VictimEnemy, Vector3d Origin)> killFeed = new();
    private readonly TraceRequestHelper helper;
    private readonly List<PlayerSnapshot> enemyList = new();
    private readonly HashSet<int> enemyIds = new();
    private readonly List<int> staleIds = new();
    private readonly Dictionary<int, (bool Visible, bool Head, bool Chest)> visible = new();
    private readonly List<int> seenNow = new(), remembered = new(), slotIds = new();
    private readonly List<PlayerSnapshot> teammates = new();
    private readonly List<(int Emitter, int Channel)> staleSounds = new();
    private readonly double[] loudness = new double[SoundChannels * SoundSectors];

    public FeatureExtractorV2(FeatureSpec spec, bool freeForAll, bool threatFeatures = false, bool navFeatures = false)
    {
        NavFeatures = navFeatures;
        this.spec = spec;
        FreeForAll = freeForAll;
        ThreatFeatures = threatFeatures;
        StrictPerception = navFeatures;   // default for v2.3/v2.4; the plugin turns it on for every model (milknet_strict_perception)
        helper = new TraceRequestHelper(spec, freeForAll);
    }

    public void Reset()
    {
        lastShotTick = null;
        damageEvents.Clear();
        visibleTicks.Clear();
        memory.Clear();
        previousState.Clear();
        sounds.Clear();
        killFeed.Clear();
        hits.Clear();
    }

    private bool IsEnemy(PlayerSnapshot own, PlayerSnapshot other) => other.PlayerId != own.PlayerId && (FreeForAll || other.Team != own.Team);

    // Head and chest segments only for alive enemies inside the view frustum (by id): an enemy outside it can't be
    // visible, and v2 uses LOS only for visible enemies, so the features are identical to tracing every enemy.
    // Then the same 16 rays as v1.
    public void TraceRequests(TickInput tickInput, List<EnemySegment> segments, RayRequest[] rays)
    {
        helper.Extractor.TraceRequests(tickInput, segments, rays);
        var own = tickInput.Own;
        var ownEye = own.Eye();
        segments.RemoveAll(segment =>
        {
            var (bearing, elevation, _) = Egocentric(ownEye, own.Yaw, own.Pitch, segment.IsHead ? segment.End : new Vector3d(segment.End.X, segment.End.Y, segment.End.Z + FeatureSpec.ChestBelowEye));
            return !(Math.Abs(bearing) <= FeatureSpec.FovHalfHorizontalDegrees && Math.Abs(elevation) <= FeatureSpec.FovHalfVerticalDegrees);
        });
    }

    public static (double Bearing, double Elevation, double Distance) Egocentric(Vector3d ownEye, double ownYaw, double ownPitch, Vector3d point)
    {
        double offsetX = point.X - ownEye.X, offsetY = point.Y - ownEye.Y, offsetZ = point.Z - ownEye.Z;
        double horizontal = Math.Sqrt(offsetX * offsetX + offsetY * offsetY);
        double bearing = FeatureExtractor.WrapDegrees(Math.Atan2(offsetY, offsetX) * 180.0 / Math.PI - ownYaw);
        double elevation = Math.Atan2(offsetZ, horizontal) * 180.0 / Math.PI + ownPitch;
        return (bearing, elevation, Math.Sqrt(horizontal * horizontal + offsetZ * offsetZ));
    }

    public static bool SegmentHitsSphere(Vector3d start, Vector3d end, Vector3d centre, double radius)
    {
        double directionX = end.X - start.X, directionY = end.Y - start.Y, directionZ = end.Z - start.Z;
        double lengthSquared = directionX * directionX + directionY * directionY + directionZ * directionZ;
        if (lengthSquared <= 1e-9) return (start - centre).Length() <= radius;
        double along = Math.Clamp(((centre.X - start.X) * directionX + (centre.Y - start.Y) * directionY + (centre.Z - start.Z) * directionZ) / lengthSquared, 0.0, 1.0);
        var closest = new Vector3d(start.X + along * directionX, start.Y + along * directionY, start.Z + along * directionZ);
        return (closest - centre).Length() <= radius;
    }

    public static int SoundSector(double bearingDegrees)
    {
        double shifted = (bearingDegrees + 22.5) % 360.0;
        if (shifted < 0) shifted += 360.0;
        return (int)Math.Floor(shifted / 45.0) % SoundSectors;
    }

    private void UpdateSounds(TickInput tickInput)
    {
        var own = tickInput.Own;
        foreach (var other in tickInput.Others)
        {
            if (!other.Alive)
            {
                previousState.Remove(other.PlayerId);
                continue;
            }
            bool hadPrevious = previousState.TryGetValue(other.PlayerId, out var previous);
            var current = (other.IsAirborne, other.ClipAmmo, other.ItemDefinitionIndex);
            previousState[other.PlayerId] = current;
            if (!IsEnemy(own, other)) continue;
            double soundDistance = StrictPerception ? Egocentric(own.Eye(), own.Yaw, own.Pitch, new Vector3d(other.Origin.X, other.Origin.Y, other.Origin.Z + FeatureSpec.EyeHeightStanding)).Distance : 0.0;
            double capDistance = HearRadiusCap > 0 || HearMinVolume > 0 ? Egocentric(own.Eye(), own.Yaw, own.Pitch, new Vector3d(other.Origin.X, other.Origin.Y, other.Origin.Z + FeatureSpec.EyeHeightStanding)).Distance : 0.0;
            bool Heard(int channel)
            {
                bool heard = (!StrictPerception || soundDistance < SoundRangeUnits[channel]) && WithinCap(capDistance)
                             && (HearMinVolume <= 0 || PerceivedVolume(channel, other.ItemDefinitionIndex, capDistance) >= HearMinVolume);
                return heard;
            }
            double speed = Math.Sqrt(other.Velocity.X * other.Velocity.X + other.Velocity.Y * other.Velocity.Y);
            if (Heard(0) && !other.IsAirborne && speed >= FootstepMinSpeed && !other.IsWalking && other.DuckAmount < 0.5)
                { sounds[(other.PlayerId, 0)] = (tickInput.Tick, other.Origin); SoundsStored++; }
            if (Heard(1) && tickInput.FiredIds.Contains(other.PlayerId)) { sounds[(other.PlayerId, 1)] = (tickInput.Tick, other.Origin); SoundsStored++; }
            if (hadPrevious)
            {
                bool jumpedOrLanded = previous.Airborne != current.IsAirborne;
                bool reloaded = current.ItemDefinitionIndex == previous.Item && current.ClipAmmo > previous.Clip;
                bool switched = current.ItemDefinitionIndex != previous.Item;
                if (Heard(2) && (jumpedOrLanded || reloaded || switched)) { sounds[(other.PlayerId, 2)] = (tickInput.Tick, other.Origin); SoundsStored++; }
            }
        }
        staleSounds.Clear();
        foreach (var pair in sounds) if (pair.Value.Tick <= tickInput.Tick - SoundMemoryTicks) staleSounds.Add(pair.Key);
        foreach (var key in staleSounds) sounds.Remove(key);
    }

    public void Step(TickInput tickInput, IReadOnlyDictionary<int, (bool Head, bool Chest)> enemyLos, double[] rayHitDistances, float[] features)
    {
        var own = tickInput.Own;
        int tick = tickInput.Tick;
        if (tickInput.SpawnedIds.Contains(own.PlayerId)) Reset();
        foreach (int spawnedId in tickInput.SpawnedIds)
        {
            visibleTicks.Remove(spawnedId);
            memory.Remove(spawnedId);
            previousState.Remove(spawnedId);
        }
        if (tickInput.OwnFired) lastShotTick = tick;
        if (tickInput.OwnDamageTaken > 0) damageEvents.Add((tick, tickInput.OwnDamageTaken));
        damageEvents.RemoveAll(entry => entry.Tick <= tick - FeatureSpec.DamageWindowTicks);
        UpdateSounds(tickInput);
        foreach (var death in tickInput.Deaths)
        {
            PlayerSnapshot? victim = null;
            foreach (var other in tickInput.Others) if (other.PlayerId == death.Victim) { victim = other; break; }
            bool victimEnemy = victim != null && IsEnemy(own, victim);
            killFeed.Add((tick, victimEnemy, death.Origin));
            memory.Remove(death.Victim);
        }
        killFeed.RemoveAll(entry => entry.Tick <= tick - KillFeedTicks);
        while (killFeed.Count > KillFeedSlots) killFeed.RemoveAt(0);

        var ownEye = own.Eye();
        enemyList.Clear();
        enemyIds.Clear();
        foreach (var other in tickInput.Others)
            if (other.Alive && IsEnemy(own, other)) { enemyList.Add(other); enemyIds.Add(other.PlayerId); }
        enemyList.Sort((first, second) => first.PlayerId.CompareTo(second.PlayerId));
        staleIds.Clear();
        foreach (int knownId in visibleTicks.Keys) if (!enemyIds.Contains(knownId)) staleIds.Add(knownId);
        foreach (int staleId in staleIds) visibleTicks.Remove(staleId);
        staleIds.Clear();
        foreach (var pair in memory) if (!enemyIds.Contains(pair.Key) || pair.Value.Tick <= tick - MemoryTicks) staleIds.Add(pair.Key);
        foreach (int staleId in staleIds) memory.Remove(staleId);
        visible.Clear();
        foreach (var enemy in enemyList)
        {
            var (headClear, chestClear) = enemyLos.TryGetValue(enemy.PlayerId, out var los) ? los : (false, false);
            var (bearing, elevation, _) = Egocentric(ownEye, own.Yaw, own.Pitch, enemy.Eye());
            bool inView = Math.Abs(bearing) <= FeatureSpec.FovHalfHorizontalDegrees && Math.Abs(elevation) <= FeatureSpec.FovHalfVerticalDegrees;
            bool isVisible = (headClear || chestClear) && inView;
            if (isVisible)
                foreach (var centre in tickInput.Smokes)
                    if (SegmentHitsSphere(ownEye, enemy.Eye(), centre, SmokeRadiusUnits)) { isVisible = false; break; }
            visible[enemy.PlayerId] = (isVisible, headClear, chestClear);
            visibleTicks[enemy.PlayerId] = isVisible ? (visibleTicks.TryGetValue(enemy.PlayerId, out int count) ? count : 0) + 1 : 0;
            if (isVisible) memory[enemy.PlayerId] = (enemy.Eye(), tick, false);
            else if (!FreeForAll && enemy.Spotted) memory[enemy.PlayerId] = (enemy.Eye(), tick, true);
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
        features[OwnFlashIndex] = (float)Math.Min(Math.Max(own.FlashDuration, 0.0) / FlashScaleSeconds, 1.0);
        features[OwnMoneyIndex] = (float)Math.Min(Math.Max(own.Money, 0.0) / MoneyScale, 1.0);

        PlayerSnapshot EnemyById(int id) { foreach (var enemy in enemyList) if (enemy.PlayerId == id) return enemy; throw new KeyNotFoundException(); }
        seenNow.Clear();
        foreach (var pair in visible) if (pair.Value.Visible) seenNow.Add(pair.Key);
        seenNow.Sort((first, second) =>
        {
            int byDistance = (EnemyById(first).Eye() - ownEye).Length().CompareTo((EnemyById(second).Eye() - ownEye).Length());
            return byDistance != 0 ? byDistance : first.CompareTo(second);
        });
        remembered.Clear();
        foreach (int id in memory.Keys) if (!(visible.TryGetValue(id, out var state) && state.Visible)) remembered.Add(id);
        remembered.Sort((first, second) =>
        {
            int byAge = (tick - memory[first].Tick).CompareTo(tick - memory[second].Tick);
            return byAge != 0 ? byAge : first.CompareTo(second);
        });
        slotIds.Clear();
        foreach (int id in seenNow) if (slotIds.Count < EnemySlots) slotIds.Add(id);
        foreach (int id in remembered) if (slotIds.Count < EnemySlots) slotIds.Add(id);
        for (int slot = 0; slot < slotIds.Count; slot++)
        {
            int enemyId = slotIds[slot];
            int slotBase = OwnBlockSize + slot * EnemyBlockSize;
            features[slotBase + SlotPresent] = 1f;
            double bearing, elevationHead, elevationChest, distance;
            if (slot < seenNow.Count)
            {
                var enemy = EnemyById(enemyId);
                var offset = enemy.Eye() - ownEye;
                (bearing, elevationHead, distance) = Egocentric(ownEye, own.Yaw, own.Pitch, enemy.Eye());
                (_, elevationChest, _) = Egocentric(ownEye, own.Yaw, own.Pitch, enemy.Chest());
                double relativeX = enemy.Velocity.X - ownVelocity.X, relativeY = enemy.Velocity.Y - ownVelocity.Y, relativeZ = enemy.Velocity.Z - ownVelocity.Z;
                double facing = FeatureExtractor.WrapDegrees(Math.Atan2(-offset.Y, -offset.X) * 180.0 / Math.PI - enemy.Yaw) * Math.PI / 180.0;
                features[slotBase + SlotVisible] = 1f;
                features[slotBase + SlotRelVelForward] = (float)((relativeX * forwardX + relativeY * forwardY) / FeatureSpec.VelocityScale);
                features[slotBase + SlotRelVelRight] = (float)((relativeX * rightX + relativeY * rightY) / FeatureSpec.VelocityScale);
                features[slotBase + SlotRelVelUp] = (float)(relativeZ / FeatureSpec.VelocityScale);
                features[slotBase + SlotLosHead] = visible[enemyId].Head ? 1f : 0f;
                features[slotBase + SlotLosChest] = visible[enemyId].Chest ? 1f : 0f;
                features[slotBase + SlotTimeVisible] = (float)((double)Math.Min(visibleTicks[enemyId], FeatureSpec.VisibleCapTicks) / FeatureSpec.VisibleCapTicks);
                features[slotBase + SlotFacingCos] = (float)Math.Cos(facing);
            }
            else
            {
                var (rememberedEye, seenTick, fromRadar) = memory[enemyId];
                (bearing, elevationHead, distance) = Egocentric(ownEye, own.Yaw, own.Pitch, rememberedEye);
                (_, elevationChest, _) = Egocentric(ownEye, own.Yaw, own.Pitch, new Vector3d(rememberedEye.X, rememberedEye.Y, rememberedEye.Z - FeatureSpec.ChestBelowEye));
                features[slotBase + SlotTimeSinceSeen] = (float)((double)Math.Min(tick - seenTick, MemoryTicks) / MemoryTicks);
                features[slotBase + SlotFromRadar] = fromRadar ? 1f : 0f;
            }
            features[slotBase + SlotBearingSin] = (float)Math.Sin(bearing * Math.PI / 180.0);
            features[slotBase + SlotBearingCos] = (float)Math.Cos(bearing * Math.PI / 180.0);
            features[slotBase + SlotElevationHead] = (float)Math.Clamp(elevationHead / FeatureSpec.ElevationScaleDegrees, -FeatureSpec.ElevationClip, FeatureSpec.ElevationClip);
            features[slotBase + SlotElevationChest] = (float)Math.Clamp(elevationChest / FeatureSpec.ElevationScaleDegrees, -FeatureSpec.ElevationClip, FeatureSpec.ElevationClip);
            features[slotBase + SlotDistance] = (float)Math.Min(distance / FeatureSpec.DistanceScale, FeatureSpec.DistanceClip);
        }

        Array.Clear(loudness);
        foreach (var ((_, channel), (soundTick, origin)) in sounds)
        {
            double channelRange = SoundRangeUnits[channel];
            var (bearing, _, distance) = Egocentric(ownEye, own.Yaw, own.Pitch, new Vector3d(origin.X, origin.Y, origin.Z + FeatureSpec.EyeHeightStanding));
            if (distance >= channelRange || !WithinCap(distance)) continue;
            double value = (1.0 - (double)(tick - soundTick) / SoundMemoryTicks) * (1.0 - distance / channelRange);
            int index = channel * SoundSectors + SoundSector(bearing);
            loudness[index] = Math.Max(loudness[index], value);
        }
        for (int index = 0; index < loudness.Length; index++) features[SoundBase + index] = (float)loudness[index];

        teammates.Clear();
        if (!FreeForAll)
            foreach (var other in tickInput.Others)
                if (other.Alive && other.PlayerId != own.PlayerId && other.Team == own.Team) teammates.Add(other);
        teammates.Sort((first, second) =>
        {
            int byDistance = (first.Eye() - ownEye).Length().CompareTo((second.Eye() - ownEye).Length());
            return byDistance != 0 ? byDistance : first.PlayerId.CompareTo(second.PlayerId);
        });
        for (int slot = 0; slot < Math.Min(TeammateSlots, teammates.Count); slot++)
        {
            var (bearing, _, distance) = Egocentric(ownEye, own.Yaw, own.Pitch, teammates[slot].Eye());
            int slotBase = MateBase + slot * 5;
            features[slotBase] = 1f;
            features[slotBase + 1] = (float)Math.Sin(bearing * Math.PI / 180.0);
            features[slotBase + 2] = (float)Math.Cos(bearing * Math.PI / 180.0);
            features[slotBase + 3] = (float)Math.Min(distance / FeatureSpec.DistanceScale, FeatureSpec.DistanceClip);
            features[slotBase + 4] = (float)FeatureExtractor.HealthBucket(teammates[slot].Health);
        }
        features[AliveTeammatesIndex] = (float)(teammates.Count / AliveTeammateScale);
        features[AliveEnemiesIndex] = (float)Math.Min(enemyList.Count / AliveEnemyScale, 1.5);

        for (int slot = 0; slot < killFeed.Count; slot++)
        {
            var (killTick, victimEnemy, victimOrigin) = killFeed[killFeed.Count - 1 - slot];
            var (bearing, _, distance) = Egocentric(ownEye, own.Yaw, own.Pitch, new Vector3d(victimOrigin.X, victimOrigin.Y, victimOrigin.Z + FeatureSpec.EyeHeightStanding));
            int slotBase = KillBase + slot * 6;
            features[slotBase] = 1f;
            features[slotBase + 1] = (float)((double)(tick - killTick) / KillFeedTicks);
            features[slotBase + 2] = victimEnemy ? 1f : 0f;
            features[slotBase + 3] = (float)Math.Sin(bearing * Math.PI / 180.0);
            features[slotBase + 4] = (float)Math.Cos(bearing * Math.PI / 180.0);
            features[slotBase + 5] = (float)Math.Min(distance / FeatureSpec.DistanceScale, FeatureSpec.DistanceClip);
            if (StrictPerception && victimEnemy) { features[slotBase + 3] = 0f; features[slotBase + 4] = 0f; features[slotBase + 5] = 0f; }
        }

        for (int group = 0; group < 2; group++)
        {
            var centres = group == 0 ? tickInput.Smokes : tickInput.Fires;
            if (centres.Count == 0) continue;
            var nearest = centres[0];
            double nearestDistance = (nearest - ownEye).Length();
            foreach (var centre in centres)
            {
                double centreDistance = (centre - ownEye).Length();
                if (centreDistance < nearestDistance) { nearest = centre; nearestDistance = centreDistance; }
            }
            var (bearing, _, distance) = Egocentric(ownEye, own.Yaw, own.Pitch, nearest);
            if (distance > UtilityRangeUnits) continue;
            int groupBase = UtilityBase + group * 4;
            features[groupBase] = 1f;
            features[groupBase + 1] = (float)Math.Sin(bearing * Math.PI / 180.0);
            features[groupBase + 2] = (float)Math.Cos(bearing * Math.PI / 180.0);
            features[groupBase + 3] = (float)Math.Min(distance / FeatureSpec.DistanceScale, FeatureSpec.DistanceClip);
        }

        for (int rayIndex = 0; rayIndex < FeatureSpec.RayCount; rayIndex++)
            features[RayBase + rayIndex] = (float)(Math.Min(rayHitDistances[rayIndex], FeatureSpec.RayMaxDistance) / FeatureSpec.RayMaxDistance);
        if (NavFeatures)
        {
            if (Nav != null) Nav.Features(own, features.AsSpan(NavBase, 27));
            else Array.Clear(features, NavBase, 27);
        }
        if (!ThreatFeatures) return;

        foreach (int attackerId in tickInput.HitsOnOwn)
        {
            if (attackerId == own.PlayerId) continue;
            foreach (var other in tickInput.Others)
                if (other.PlayerId == attackerId) { hits.Add((tick, other.Eye())); break; }
        }
        hits.RemoveAll(hit => hit.Tick <= tick - HitIndicatorTicks);
        while (hits.Count > HitSlots) hits.RemoveAt(0);
        for (int slot = 0; slot < hits.Count; slot++)
        {
            var (hitTick, attackerEye) = hits[hits.Count - 1 - slot];
            var (bearing, _, _) = Egocentric(ownEye, own.Yaw, own.Pitch, attackerEye);
            int slotBase = ThreatBase + slot * 4;
            features[slotBase] = 1f;
            features[slotBase + 1] = (float)((double)(tick - hitTick) / HitIndicatorTicks);
            features[slotBase + 2] = (float)Math.Sin(bearing * Math.PI / 180.0);
            features[slotBase + 3] = (float)Math.Cos(bearing * Math.PI / 180.0);
        }
        bool haveThreat = false;
        int newestTick = 0;
        double newestBearing = 0, newestDistance = 0;
        foreach (var ((emitter, channel), (soundTick, origin)) in sounds.OrderBy(pair => pair.Key))
        {
            if (channel == 2 || (visible.TryGetValue(emitter, out var state) && state.Visible)) continue;
            double channelRange = SoundRangeUnits[channel];
            var (bearing, _, distance) = Egocentric(ownEye, own.Yaw, own.Pitch, new Vector3d(origin.X, origin.Y, origin.Z + FeatureSpec.EyeHeightStanding));
            if (distance >= channelRange || !WithinCap(distance)) continue;
            if (!haveThreat || soundTick > newestTick || (soundTick == newestTick && distance < newestDistance))
            {
                haveThreat = true;
                newestTick = soundTick;
                newestBearing = bearing;
                newestDistance = distance;
            }
        }
        if (haveThreat)
        {
            int threatBase = ThreatBase + HitSlots * 4;
            features[threatBase] = 1f;
            features[threatBase + 1] = (float)Math.Sin(newestBearing * Math.PI / 180.0);
            features[threatBase + 2] = (float)Math.Cos(newestBearing * Math.PI / 180.0);
            features[threatBase + 3] = (float)Math.Min(newestDistance / FeatureSpec.DistanceScale, FeatureSpec.DistanceClip);
            features[threatBase + 4] = (float)((double)(tick - newestTick) / SoundMemoryTicks);
        }
    }

    // Reuses the v1 extractor for the identical trace requests.
    private sealed class TraceRequestHelper
    {
        public readonly FeatureExtractor Extractor;
        public TraceRequestHelper(FeatureSpec spec, bool freeForAll) => Extractor = new FeatureExtractor(spec, freeForAll);
    }
}
