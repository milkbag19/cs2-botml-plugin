namespace MilkNet.Runtime;

// Hearing block H64 of spec 8 (generation 3.2.0): an exact port of pipeline/hearing_v64.py (constants:
// spec/hearing_v64.json, goldens: spec/golden/hearing_v64_golden.json and features_v64_golden.json).
//   [0, 48)   6 type channels x 8 sectors of 45 deg (footstep, jump_land, gunfire, reload, switch, gear): max volume x freshness
//   [48, 55)  top sound 1: bearing sin, bearing cos, elevation, volume at emission, age, occluded, shot loudness class
//   [55, 62)  top sound 2 (next-highest salience from a different emitter), same fields
//   62        noise density = log1p(live memory entries) / log1p(32), clipped to 1
//   63        onset: a new sound was stored this tick
// Sounds come from enemies only, derived from tick state + weapon_fire events (the same offline and live). Occlusion is the
// eye-to-eye segment, asked only for emitters with an audible emission this tick (TraceRequests); a footstep-only emitter
// reuses its last answer for FootstepTraceRefreshTicks. The arithmetic follows the Python order (math.radians/degrees as a
// multiplication by the constant ratio, math.hypot as CPython's corrected vector norm, math.log1p as an exact table).
public sealed class HearingV64
{
    public static readonly string[] SoundTypes = { "footstep", "jump_land", "gunfire", "reload", "switch", "gear" };
    public const int Footstep = 0, JumpLand = 1, Gunfire = 2, Reload = 3, Switch = 4, Gear = 5;
    public const int TypeCount = 6, Sectors = 8;
    public static readonly double[] TypeRangeUnits = { 1100.0, 800.0, 2500.0, 800.0, 800.0, 800.0 };
    public static readonly double[] TypeWeight = { 0.7, 0.7, 1.0, 0.4, 0.4, 0.4 };
    public const double LoudnessFootstep = 1.0, LoudnessJumpLand = 0.6, LoudnessShotLoud = 1.3, LoudnessShotNormal = 1.0,
        LoudnessShotPistol = 0.8, LoudnessShotSuppressed = 0.35, LoudnessReload = 0.6, LoudnessSwitch = 0.6, LoudnessKnife = 0.3,
        LoudnessGrenade = 0.4;
    public const double VolumeScale = 1.3, OcclusionFactor = 0.5, MinVolume = 0.02;
    public const int MemoryTicks = 64;
    public const double FootstepMinSpeed = 135.0, FootstepMaxDuck = 0.5, LandMinFallSpeed = 320.0;
    public const int FootstepTraceRefreshTicks = 8;
    public const double ElevationScaleDegrees = 45.0;
    public const int DensityScaleCount = 32;
    public const double EmissionHeight = FeatureSpec.EyeHeightStanding;
    public static readonly int[] AwpItems = { 9 };
    public static readonly int[] PistolItems = { 1, 2, 3, 4, 30, 32, 36, 61, 63, 64 };
    public static readonly int[] ThrowItems = { 43, 44, 45, 46, 47, 48, 49 };
    public static readonly string[] TopFields = { "bearing_sin", "bearing_cos", "elevation", "volume", "age", "occluded", "shot_class" };
    public const int TopSlots = 2, TopFieldCount = 7;
    public const int SectorBase = 0, TopBase = TypeCount * Sectors;                  // 48
    public const int DensityIndex = TopBase + TopSlots * TopFieldCount;              // 62
    public const int OnsetIndex = DensityIndex + 1, HearingCount = OnsetIndex + 1;   // 64
    public static readonly string[] HearingNames = BuildNames();
    public static readonly bool[] SignedColumns = HearingNames.Select(name => name.StartsWith("hear_top") &&
        (name.EndsWith("bearing_sin") || name.EndsWith("bearing_cos") || name.EndsWith("elevation"))).ToArray();
    public static readonly double[] QuantScale = SignedColumns.Select(signed => signed ? 2.0 / 255.0 : 1.0 / 255.0).ToArray();
    public static readonly double[] QuantOffset = SignedColumns.Select(signed => signed ? -1.0 : 0.0).ToArray();
    private const double DegreesToRadians = Math.PI / 180.0, RadiansToDegrees = 180.0 / Math.PI;
    // math.log1p(n) for n = 0..32 as CPython/glibc computes it (log(n + 1) differs in the last bit for n = 2 and 13)
    private static readonly double[] Log1pOfCount =
    {
        0.0, 0.6931471805599453, 1.0986122886681096, 1.3862943611198906, 1.6094379124341003, 1.791759469228055, 1.9459101490553132,
        2.0794415416798357, 2.1972245773362196, 2.302585092994046, 2.3978952727983707, 2.4849066497880004, 2.5649493574615367,
        2.639057329615259, 2.70805020110221, 2.772588722239781, 2.833213344056216, 2.8903717578961645, 2.9444389791664403,
        2.995732273553991, 3.044522437723423, 3.091042453358316, 3.1354942159291497, 3.1780538303479458, 3.2188758248682006,
        3.258096538021482, 3.295836866004329, 3.332204510175204, 3.367295829986474, 3.4011973816621555, 3.4339872044851463,
        3.4657359027997265, 3.4965075614664802,
    };

    public readonly record struct Emission(int Emitter, int Type, double Loudness, double ShotClass, Vector3d Point, double Distance);
    private readonly record struct SoundEntry(int Tick, Vector3d Point, double Volume, bool Occluded, double ShotClass);
    private readonly record struct RankedSound(double Salience, int Tick, double Distance, int Emitter, int Type,
                                               double Bearing, double Elevation, double Volume, double Age, bool Occluded, double ShotClass);

    public bool FreeForAll { get; }
    private readonly FeatureSpec spec;
    private readonly Dictionary<int, (bool Airborne, int Clip, int Item, double VelocityZ)> previousState = new();
    private readonly Dictionary<(int Emitter, int Type), SoundEntry> sounds = new();
    private readonly Dictionary<int, (int Tick, bool Occluded)> occlusionCache = new();
    private readonly List<PlayerSnapshot> sortedOthers = new();
    private readonly List<Emission> found = new();
    private readonly List<(int Type, double Loudness, double ShotClass)> emitted = new();
    private readonly List<(int Emitter, int Type)> staleKeys = new();
    private readonly Dictionary<int, bool> occludedByEmitter = new();
    private readonly List<RankedSound> ranked = new();
    private readonly List<int> noSpawnedIds = new();   // Step applies the spawn resets before its trace decisions
    private readonly Comparison<RankedSound> rankOrder = CompareRanked;
    public long TracesRequested { get; private set; }   // telemetry: occlusion answers read by Step (hearing traces)
    public long SoundsStored { get; private set; }      // telemetry: entries stored (audible emissions heard)
    public long FootstepsStored { get; private set; }   // validation telemetry: footstep onsets (first footstep of a run)
    public long ReloadsStored { get; private set; }     // validation telemetry: derived reloads stored

    public HearingV64(FeatureSpec spec, bool freeForAll)
    {
        this.spec = spec;
        FreeForAll = freeForAll;
    }

    public void Reset()
    {
        previousState.Clear();
        sounds.Clear();
        occlusionCache.Clear();
    }

    private static string[] BuildNames()
    {
        var names = new List<string>();
        foreach (string type in SoundTypes) for (int sector = 0; sector < Sectors; sector++) names.Add($"hear_{type}_{sector * 45:000}");
        for (int slot = 0; slot < TopSlots; slot++) foreach (string field in TopFields) names.Add($"hear_top{slot + 1}_{field}");
        names.Add("hear_density");
        names.Add("hear_onset");
        return names.ToArray();
    }

    private bool IsEnemy(PlayerSnapshot own, PlayerSnapshot other) => other.PlayerId != own.PlayerId && (FreeForAll || other.Team != own.Team);

    // (type, base loudness, shot class) of a weapon_fire event from the emitter's item def at that tick
    public (int Type, double Loudness) FireSound(int itemDefinitionIndex, bool silenced)
    {
        if (spec.WeaponClassIndex(itemDefinitionIndex) == FeatureSpec.WeaponClassKnife) return (Gear, LoudnessKnife);
        if (Array.IndexOf(ThrowItems, itemDefinitionIndex) >= 0) return (Gear, LoudnessGrenade);
        if (silenced) return (Gunfire, LoudnessShotSuppressed);
        if (Array.IndexOf(AwpItems, itemDefinitionIndex) >= 0) return (Gunfire, LoudnessShotLoud);
        if (Array.IndexOf(PistolItems, itemDefinitionIndex) >= 0) return (Gunfire, LoudnessShotPistol);
        return (Gunfire, LoudnessShotNormal);
    }

    public static int SoundSector(double bearingDegrees)
    {
        double shifted = PythonModulo(bearingDegrees + 22.5, 360.0);
        return (int)Math.Floor(shifted / 45.0) % Sectors;
    }

    private static double PythonModulo(double value, double divisor)
    {
        double remainder = value % divisor;
        if (remainder != 0 && (divisor < 0) != (remainder < 0)) remainder += divisor;
        return remainder;
    }

    // CPython 3.12 math.hypot (vector_norm for two coordinates: lossless scaling and squaring, compensated sums and a
    // differential correction), so distances and speeds round the same way as the reference.
    public static double PythonHypot(double first, double second)
    {
        first = Math.Abs(first);
        second = Math.Abs(second);
        double largest = Math.Max(first, second);
        if (double.IsInfinity(largest)) return largest;
        if (double.IsNaN(first) || double.IsNaN(second)) return double.NaN;
        if (largest == 0.0) return largest;
        if (largest < 2.2250738585072014e-308) return Math.Sqrt(first * first + second * second);   // subnormal: not reached by game coordinates
        int exponent = Math.ILogB(largest) + 1;
        double scale = Math.ScaleB(1.0, -exponent);
        double compensatedSum = 1.0, productErrors = 0.0, sumErrors = 0.0;
        AddSquare(first * scale, ref compensatedSum, ref productErrors, ref sumErrors);
        AddSquare(second * scale, ref compensatedSum, ref productErrors, ref sumErrors);
        double root = Math.Sqrt(compensatedSum - 1.0 + (productErrors + sumErrors));
        double negativeSquare = -root * root;
        double negativeSquareError = Math.FusedMultiplyAdd(-root, root, -negativeSquare);
        double correctedSum = compensatedSum + negativeSquare;
        double correctedSumError = (compensatedSum - correctedSum) + negativeSquare;
        productErrors += negativeSquareError;
        sumErrors += correctedSumError;
        double residual = correctedSum - 1.0 + (productErrors + sumErrors);
        root += residual / (2.0 * root);
        return root / scale;
    }

    private static void AddSquare(double scaled, ref double compensatedSum, ref double productErrors, ref double sumErrors)
    {
        double square = scaled * scaled;
        double squareError = Math.FusedMultiplyAdd(scaled, scaled, -square);
        double sum = compensatedSum + square;
        double sumError = (compensatedSum - sum) + square;
        compensatedSum = sum;
        productErrors += squareError;
        sumErrors += sumError;
    }

    public static Vector3d EmissionPoint(Vector3d origin) => new(origin.X, origin.Y, origin.Z + EmissionHeight);

    // (bearing deg + = left, elevation deg world up, 3D distance) from the listener's eye to a point
    public static (double Bearing, double Elevation, double Distance) ListenerGeometry(Vector3d ownEye, double ownYaw, Vector3d point)
    {
        double offsetX = point.X - ownEye.X, offsetY = point.Y - ownEye.Y, offsetZ = point.Z - ownEye.Z;
        double horizontal = PythonHypot(offsetX, offsetY);
        double bearing = PythonModulo(Math.Atan2(offsetY, offsetX) * RadiansToDegrees - ownYaw + 180.0, 360.0) - 180.0;
        double elevation = Math.Atan2(offsetZ, horizontal) * RadiansToDegrees;
        return (bearing, elevation, Math.Sqrt(horizontal * horizontal + offsetZ * offsetZ));
    }

    // Audible (unoccluded volume >= MinVolume, in range) emissions this tick without changing any state, by emitter then type.
    // A player's position is read only after it emitted a sound (the structural leak guard).
    public List<Emission> Emissions(TickInput tickInput)
    {
        found.Clear();
        var own = tickInput.Own;
        var ownEye = own.Eye();
        bool ownSpawned = tickInput.SpawnedIds.Contains(own.PlayerId);
        sortedOthers.Clear();
        sortedOthers.AddRange(tickInput.Others);
        sortedOthers.Sort((first, second) => first.PlayerId.CompareTo(second.PlayerId));
        foreach (var other in sortedOthers)
        {
            if (!other.Alive || !IsEnemy(own, other)) continue;
            bool hasPrevious = !(ownSpawned || tickInput.SpawnedIds.Contains(other.PlayerId)) && previousState.TryGetValue(other.PlayerId, out _);
            var previous = hasPrevious ? previousState[other.PlayerId] : default;
            emitted.Clear();
            double speed = PythonHypot(other.Velocity.X, other.Velocity.Y);
            if (!other.IsAirborne && speed >= FootstepMinSpeed && !other.IsWalking && other.DuckAmount < FootstepMaxDuck)
                emitted.Add((Footstep, LoudnessFootstep, 0.0));
            if (hasPrevious)
            {
                bool takeoff = other.IsAirborne && !previous.Airborne;
                bool landing = previous.Airborne && !other.IsAirborne && -previous.VelocityZ >= LandMinFallSpeed;
                if (takeoff || landing) emitted.Add((JumpLand, LoudnessJumpLand, 0.0));
            }
            if (tickInput.FiredIds.Contains(other.PlayerId))
            {
                var (type, loudness) = FireSound(other.ItemDefinitionIndex, tickInput.FiredSilencedIds.Contains(other.PlayerId));
                emitted.Add((type, loudness, type == Gunfire ? loudness / VolumeScale : 0.0));
            }
            if (hasPrevious)
            {
                if (other.ItemDefinitionIndex == previous.Item && other.ClipAmmo > previous.Clip) emitted.Add((Reload, LoudnessReload, 0.0));
                if (other.ItemDefinitionIndex != previous.Item) emitted.Add((Switch, LoudnessSwitch, 0.0));
            }
            if (emitted.Count == 0) continue;
            var point = EmissionPoint(other.Origin);
            var (_, _, distance) = ListenerGeometry(ownEye, own.Yaw, point);
            emitted.Sort((first, second) => first.Type.CompareTo(second.Type));
            foreach (var (type, loudness, shotClass) in emitted)
            {
                double soundRange = TypeRangeUnits[type];
                if (distance < soundRange && loudness * Math.Max(0.0, 1.0 - distance / soundRange) >= MinVolume)
                    found.Add(new Emission(other.PlayerId, type, loudness, shotClass, point, distance));
            }
        }
        return found;
    }

    private static bool NeedsTrace(List<Emission> emissions, int emitter, int tick, Dictionary<int, (int Tick, bool Occluded)> cache, bool cacheCleared, List<int> spawnedIds)
    {
        foreach (var emission in emissions) if (emission.Emitter == emitter && emission.Type != Footstep) return true;
        if (cacheCleared || spawnedIds.Contains(emitter) || !cache.TryGetValue(emitter, out var cached)) return true;
        return tick - cached.Tick >= FootstepTraceRefreshTicks;
    }

    // Emitter ids whose eye-to-eye occlusion this tick's Step will read (sorted). Never an inaudible player. Call before Step
    // for the same tick; it changes no state.
    public void TraceRequests(TickInput tickInput, List<int> emitters)
    {
        emitters.Clear();
        bool cacheCleared = tickInput.SpawnedIds.Contains(tickInput.Own.PlayerId);
        var emissions = Emissions(tickInput);
        foreach (var emission in emissions)
        {
            if (emitters.Count > 0 && emitters[^1] == emission.Emitter) continue;   // emissions are grouped by emitter, ascending
            if (NeedsTrace(emissions, emission.Emitter, tickInput.Tick, occlusionCache, cacheCleared, tickInput.SpawnedIds)) emitters.Add(emission.Emitter);
        }
    }

    // 64 floats before quantisation. soundLos(emitter) -> true when the eye-to-eye segment is clear; it is called only for the
    // emitters of TraceRequests(tickInput). isVisible(enemy): visible on screen now (the base extractor's current set).
    public void Step(TickInput tickInput, Func<int, bool> soundLos, Func<int, bool> isVisible, Span<double> output)
    {
        var own = tickInput.Own;
        int tick = tickInput.Tick;
        if (tickInput.SpawnedIds.Contains(own.PlayerId)) Reset();
        foreach (int spawnedId in tickInput.SpawnedIds)
        {
            previousState.Remove(spawnedId);
            occlusionCache.Remove(spawnedId);
            staleKeys.Clear();
            foreach (var key in sounds.Keys) if (key.Emitter == spawnedId) staleKeys.Add(key);
            foreach (var key in staleKeys) sounds.Remove(key);
        }
        var emissions = Emissions(tickInput);
        foreach (var other in tickInput.Others)
        {
            if (!other.Alive)
            {
                previousState.Remove(other.PlayerId);
                occlusionCache.Remove(other.PlayerId);
                continue;
            }
            previousState[other.PlayerId] = (other.IsAirborne, other.ClipAmmo, other.ItemDefinitionIndex, other.Velocity.Z);
        }
        staleKeys.Clear();
        foreach (var pair in sounds) if (!(pair.Value.Tick > tick - MemoryTicks)) staleKeys.Add(pair.Key);
        foreach (var key in staleKeys) sounds.Remove(key);
        occludedByEmitter.Clear();
        foreach (var emission in emissions)
        {
            if (occludedByEmitter.ContainsKey(emission.Emitter)) continue;
            if (NeedsTrace(emissions, emission.Emitter, tick, occlusionCache, false, noSpawnedIds))
            {
                bool occludedNow = !soundLos(emission.Emitter);
                occlusionCache[emission.Emitter] = (tick, occludedNow);
                TracesRequested++;
            }
            occludedByEmitter[emission.Emitter] = occlusionCache[emission.Emitter].Occluded;
        }
        double onset = 0.0;
        foreach (var emission in emissions)
        {
            bool occluded = occludedByEmitter[emission.Emitter];
            double volume = emission.Loudness * Math.Max(0.0, 1.0 - emission.Distance / TypeRangeUnits[emission.Type]) * (occluded ? OcclusionFactor : 1.0);
            if (volume < MinVolume) continue;
            var key = (emission.Emitter, emission.Type);
            bool newEntry = !sounds.ContainsKey(key);
            if (emission.Type != Footstep || newEntry) onset = 1.0;
            if (emission.Type == Footstep && newEntry) FootstepsStored++;
            if (emission.Type == Reload) ReloadsStored++;
            sounds[key] = new SoundEntry(tick, emission.Point, volume / VolumeScale, occluded, emission.ShotClass);
            SoundsStored++;
        }

        output.Slice(0, HearingCount).Clear();
        var ownEye = own.Eye();
        ranked.Clear();
        foreach (var ((emitter, type), entry) in sounds)
        {
            var (bearing, elevation, distance) = ListenerGeometry(ownEye, own.Yaw, entry.Point);
            double freshness = 1.0 - (double)(tick - entry.Tick) / MemoryTicks;
            int index = SectorBase + type * Sectors + SoundSector(bearing);
            output[index] = Math.Max(output[index], entry.Volume * freshness);
            if (isVisible(emitter)) continue;
            double salience = entry.Volume * freshness * TypeWeight[type];
            ranked.Add(new RankedSound(salience, entry.Tick, distance, emitter, type, bearing, elevation, entry.Volume,
                                       (double)(tick - entry.Tick) / MemoryTicks, entry.Occluded, entry.ShotClass));
        }
        ranked.Sort(rankOrder);
        int chosen = 0, firstEmitter = int.MinValue;
        foreach (var sound in ranked)
        {
            if (chosen == 1 && sound.Emitter == firstEmitter) continue;
            int slotBase = TopBase + chosen * TopFieldCount;
            output[slotBase] = Math.Sin(sound.Bearing * DegreesToRadians);
            output[slotBase + 1] = Math.Cos(sound.Bearing * DegreesToRadians);
            output[slotBase + 2] = Math.Max(-1.0, Math.Min(1.0, sound.Elevation / ElevationScaleDegrees));
            output[slotBase + 3] = sound.Volume;
            output[slotBase + 4] = sound.Age;
            output[slotBase + 5] = sound.Occluded ? 1.0 : 0.0;
            output[slotBase + 6] = sound.ShotClass;
            if (chosen == 0) firstEmitter = sound.Emitter;
            if (++chosen == TopSlots) break;
        }
        output[DensityIndex] = sounds.Count >= DensityScaleCount ? 1.0 : Math.Min(Log1pOfCount[sounds.Count] / Log1pOfCount[DensityScaleCount], 1.0);
        output[OnsetIndex] = onset;
    }

    // (-salience, -tick, current distance, emitter, type) ascending, as the Python sort key
    private static int CompareRanked(RankedSound first, RankedSound second)
    {
        int order = second.Salience.CompareTo(first.Salience);
        if (order != 0) return order;
        order = second.Tick.CompareTo(first.Tick);
        if (order != 0) return order;
        order = first.Distance.CompareTo(second.Distance);
        if (order != 0) return order;
        order = first.Emitter.CompareTo(second.Emitter);
        return order != 0 ? order : first.Type.CompareTo(second.Type);
    }

    // u8 quantisation (storage and live): unsigned q = floor(clip(x, 0, 1) * 255 + 0.5); signed (sin, cos, elevation)
    // q = floor((clip(x, -1, 1) + 1) / 2 * 255 + 0.5)
    public static byte Quantise(int column, double value)
    {
        double shifted = SignedColumns[column] ? (Math.Clamp(value, -1.0, 1.0) + 1.0) / 2.0 : Math.Clamp(value, 0.0, 1.0);
        return (byte)Math.Clamp(Math.Floor(shifted * 255.0 + 0.5), 0.0, 255.0);
    }

    public static float Dequantise(int column, byte quantised) => (float)(quantised * QuantScale[column] + QuantOffset[column]);
}
