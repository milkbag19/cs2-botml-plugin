using System.Diagnostics;
using BotControllerApi;
using BotMl.Runtime;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Modules.Utils;

namespace BotMl;

// One bot the plugin knows about. ML bots carry a fixed tier for their whole connection; native bots are left alone.
public sealed class ManagedBot
{
    public int Slot;
    public int UserId;
    public string BaseName = "";
    public int TierIndex = -1; // -1 = native
    public string TierName => TierIndex >= 0 ? TierMix.TierOrder[TierIndex] : "native";
    public bool IsMl => TierIndex >= 0;
    public bool Degraded;
    public string DegradedReason = "";
    public TierRuntime? Tier;
    public FeatureExtractor? Extractor;
    public FeatureExtractorV2? ExtractorV2;
    public readonly float[] Hidden = new float[PolicyModel.HiddenLayers * PolicyModel.HiddenSize];
    public readonly float[] Features = new float[FeatureExtractorV2.FeatureCountV24];
    public readonly double[] RawFeatures = new double[FeatureExtractorV2.FeatureCountV24];
    public readonly double[] Perceived = new double[FeatureExtractorV2.FeatureCountV24];
    public readonly int[] SlotEnemyIds = new int[FeatureSpec.EnemySlots];
    public readonly double[] RayDistances = new double[FeatureSpec.RayCount];
    public int RayTicks;
    public bool WasAlive;
    public int LifeSerial;
    public bool PendingReset = true;
    public bool FiredSinceTick;
    public readonly List<int> HitAttackersSinceTick = new();
    public float RewardKills, RewardDamageDealt, RewardDamageTaken;   // rollout recording: reward events since the last decision   // v2.1: attacker user ids of hits on this bot since last tick
    public double DamageSinceTick;
    public float CommandedYaw = float.NaN, CommandedPitch = float.NaN;
    // Scenario start (rig only): the next action is applied relative to this view instead of the pawn's eye angles,
    // because a teleport does not move the view BotController holds for the bot.
    public float ViewOverrideYaw = float.NaN, ViewOverridePitch = float.NaN;
    public int ControlledTicks;
    public double ForwardEyeRay = FeatureSpec.RayMaxDistance;
    public bool EnemyInView;
    public double OnsetCrosshairDegrees = double.NaN;
    public bool NearEnemy, HiddenAligned;
    public double InViewBearing = double.NaN, InViewElevation = double.NaN;
    public int DebugTicksLeft;
    public int LastMoveClass = 4;
    public int LastProgressTick;
}

// The learned-bot runtime (PLAN §4, P4): per tick it snapshots every player, extracts the v1 features for every ML
// bot with engine traces, perceives them through the bot's tier, runs one batched ONNX call, samples tier-degraded
// actions and drives the bots through BotController. Fails closed: any load or hook problem leaves bots native.
public sealed class MlController : IDisposable
{
    public const string ExpectedModelSha256 = "e1b2c1430744d922d15675e7d961b3fa7e7641dfb7290d543ca6bcac8ffd69e3";
    // Pinned model files by name (botml_model): v2 = FEATURE-SPEC v1 inputs (the default), v3 = FEATURE-SPEC v2 (rig only).
    public static readonly Dictionary<string, (string Sha256, int SpecVersion)> KnownModels = new()
    {
        ["v2"] = (ExpectedModelSha256, 1),
        ["v3"] = ("c99b60e36836860c63ec55d4c5d4678ff083e019397e53cfc5d0009078fb1ddd", 2),
        ["v4"] = ("e6d41375aa170676118b85a2ea752fa080149d0680e6c9e050b5d7589e171dce", 2),   // v3 + DART view perturbation
        ["rl12"] = ("7484f80abb87f72d137bfe8421d33ae28b2d66cd40b282337eeb0737e346d9cc", 2),   // PPO iteration auto12 from v4 (frozen copy of rl)
        ["v9"] = ("V9_SHA256_PLACEHOLDER", 6),   // spec v2.4 = v2.3 + threat directions (inputs only), v7 recipe
        ["v8"] = ("019364731b776a73e8c1552095fe397dbe3ec08f78b37e09293e7b131fb729eb", 5),   // v7 + exact-weapon embedding with balanced weapon sampling
        ["v7"] = ("e7c5025180cd97fe074ba4f6c6404d7cb56439cf8a7524a95c4d4bb09844ecbc", 5),   // spec v2.3 (navigation + known angles), v4 recipe
        ["v6"] = ("0da24d529845120567e9425888f130f043282a54a2b44786fc97d8458bc375b6", 3),   // spec v2.1 (threat directions) + DART + spray + threat weighting, 204 demos
        ["v5"] = ("6345e400d55c41b892e2dd434b9240ae8dd0495b8ee4507634fdcc33ffd7c626", 2),   // v4 recipe + spray weighting, 204 demos
    };
    public string ModelName { get; set; } = "v2";
    // no hidden-player information for any spec-2.x model (kill feed without unseen positions, sounds only when audible
    // at emission); botml_strict_perception, applied to extractors built after a change (spawns, model loads)
    public bool StrictPerception { get; set; } = true;
    public double HearRadiusCap { get; set; }   // botml_hear_radius (0 = natural ranges)
    public double HearMinVolume { get; set; }   // botml_hear_min_volume_dm in deathmatch (0 = off)
    public long SoundsHeard;                    // sounds stored by learned bots' extractors (telemetry)
    public string DisplayVersion { get; private set; } = "v2";   // G.M.P from data/manifest_<id>.json (model/REGISTRY.md), else the id
    public int SpecVersion { get; private set; } = 1;
    public int FeatureCount => SpecVersion == 6 ? FeatureExtractorV2.FeatureCountV24 : SpecVersion == 5 ? FeatureExtractorV2.FeatureCountV23 : SpecVersion == 3 ? FeatureExtractorV2.FeatureCountV21 : SpecVersion == 2 ? FeatureExtractorV2.FeatureCount : FeatureSpec.FeatureCount;
    private NavTables? navTables;
    private string navTablesMap = "";
    // spec v2.3: the current map's nav tables (data/nav/<map>.bin), reloaded on a map change
    public void SetMapName(string mapName)
    {
        if (mapName == navTablesMap) return;
        navTablesMap = mapName;
        navTables = NavTables.Load(Path.Combine(moduleDirectory, "data", "nav", mapName + ".bin"));
        foreach (var bot in BotsBySlot.Values) if (bot.ExtractorV2 != null) bot.ExtractorV2.Nav = navTables;
    }
    // v2 inputs gathered from game events during the tick (cleared after extraction)
    private readonly List<int> firedUserIds = new();
    private readonly List<(int Attacker, int Victim, Vector3d Origin, bool Headshot)> deathEvents = new();
    private readonly Dictionary<int, Vector3d> activeSmokes = new(), activeFires = new();
    private readonly List<Vector3d> smokeList = new(), fireList = new();   // refreshed once per tick from the two maps
    public double TickCostLimitMilliseconds { get; set; } = 2.0;   // botml_tick_budget_ms
    private const int TickCostLimitRun = 64;
    private const int ReadbackSampleTicks = 128;
    private const float ReadbackToleranceDegrees = 1.0f;
    // An alive ML bot that gets no applied action for this many ticks (inference errors, a stalled worker, failed
    // BotController calls) is handed back to native AI instead of standing still under the lock.
    private const int StallTicks = 128;

    private readonly BotMlLog log;
    private readonly Func<int, BotDriver> driverForSlot;
    private readonly Action<int> releaseSlot;
    private readonly string moduleDirectory;
    private readonly Random random;

    public FeatureSpec? Spec { get; private set; }
    public PolicyModel? Model { get; private set; }
    private InferenceWorker? worker;
    private Dictionary<string, TierParameters>? tierTable;
    private double[] yawCenters = Array.Empty<double>(), pitchCenters = Array.Empty<double>();
    public string TierTableVersion { get; private set; } = "";
    public string LoadError { get; private set; } = "not loaded";
    public bool Loaded => Model != null && Spec != null && tierTable != null;

    public bool Enabled { get; set; }
    public bool AsyncInference { get; private set; }
    public int IntraOpThreads { get; private set; } = 1;
    public bool HooksOk { get; private set; } = true;
    public string HooksStatus { get; private set; } = "unverified";
    public bool FreeForAll { get; set; } = true;
    public int MapId { get; set; } = FeatureSpec.UnknownMapId;

    public readonly Dictionary<int, ManagedBot> BotsBySlot = new();
    public readonly MlTelemetry Telemetry = new();
    public readonly TickCostMeter TickCost = new();
    public readonly TickCostMeter InferenceCost = new();
    public readonly TickCostMeter FeatureCost = new();
    private readonly List<double> statusWindow = new();
    public double StatusP50 { get; private set; } = double.NaN;
    public double StatusP99 { get; private set; } = double.NaN;
    public long TicksRun { get; private set; }
    public long LateTicks { get; private set; }
    public long DegradeEvents { get; private set; }
    public long InferenceErrors { get; private set; }
    public long StallEvents { get; private set; }
    // True while the learned policy is actually driving bots; names carry the [AI] tier tag only then.
    public bool Driving => Enabled && Loaded && HooksOk;
    private bool releasedWhileIdle;
    public long TracesThisWindow;
    private int overBudgetRun;
    private int readbackSamples, readbackBad;
    private bool hooksDisabledLogged;

    private readonly Dictionary<int, PlayerSnapshot> snapshotsByUserId = new();
    private readonly Dictionary<int, CCSPlayerPawn> pawnsByUserId = new();
    private readonly Dictionary<int, bool> aliveByUserId = new();
    private readonly HashSet<int> spawnEventUserIds = new();
    private readonly List<int> spawnedIds = new();
    private readonly List<PlayerSnapshot> allSnapshots = new();
    private readonly List<EnemySegment> segments = new();
    private readonly RayRequest[] rays = new RayRequest[FeatureSpec.RayCount];
    private readonly Dictionary<long, bool> headLosCache = new();
    public bool ShareHeadLos { get; set; } = true;
    public int RayStride { get; set; } = 2;
    public long SharedHeadTraces;

    private static long PairKey(int firstId, int secondId) =>
        firstId < secondId ? ((long)firstId << 32) | (uint)secondId : ((long)secondId << 32) | (uint)firstId;
    private readonly Dictionary<int, (bool Head, bool Chest)> enemyLos = new();
    private readonly InferenceJob syncJob = new();
    private readonly InferenceJob[] asyncJobs = { new(), new() };
    private int asyncJobIndex;
    private readonly List<ManagedBot> tickBots = new();
    private readonly double[] uniforms = new double[TierRuntime.TickUniforms];
    private readonly double[] yawLogits = new double[TierRuntime.YawBins], pitchLogits = new double[TierRuntime.PitchBins],
        moveLogits = new double[TierRuntime.MoveClasses], buttonLogits = new double[TierRuntime.Buttons], intentLogits = new double[2];
    // CounterStrikeSharp vectors are native-backed: created on first trace so the controller can be built outside a server (tests)
    private Vector? traceStart, traceEnd;
    private readonly CounterStrikeSharp.API.Modules.Utils.TraceOptions traceOptions = new() { InteractsWith = Masks.SolidBrushOnly };
    private int serverTick;

    public MlController(BotMlLog log, string moduleDirectory, Func<int, BotDriver> driverForSlot, Action<int> releaseSlot, int seed)
    {
        this.log = log;
        this.moduleDirectory = moduleDirectory;
        this.driverForSlot = driverForSlot;
        this.releaseSlot = releaseSlot;
        random = new Random(seed);
    }

    // ---- loading ----
    private static bool nativeResolverInstalled;

    // CSS loads plugins in their own load context; point the ONNX Runtime P/Invokes at the copy shipped in the plugin dir.
    private void InstallNativeResolver()
    {
        if (nativeResolverInstalled) return;
        nativeResolverInstalled = true;
        string libraryPath = Path.Combine(moduleDirectory, "libonnxruntime.so");
        if (!File.Exists(libraryPath)) return;
        try
        {
            System.Runtime.InteropServices.NativeLibrary.SetDllImportResolver(typeof(Microsoft.ML.OnnxRuntime.InferenceSession).Assembly,
                (libraryName, _, _) => libraryName == "onnxruntime" ? System.Runtime.InteropServices.NativeLibrary.Load(libraryPath) : IntPtr.Zero);
        }
        catch (InvalidOperationException) { }
    }

    public bool Load(int intraOpThreads, bool asyncInference)
    {
        DisposeModel();
        try
        {
            InstallNativeResolver();
            string dataDirectory = Path.Combine(moduleDirectory, "data");
            Spec = FeatureSpec.Load(Path.Combine(dataDirectory, "features_v1.json"));
            (string Sha256, int SpecVersion) known;
            if (ModelName == "rl")
            {
                // rig-only PPO iterations: the trainer writes policy_rl.onnx plus its sha256 and feature spec next to it
                known = (File.ReadAllText(Path.Combine(dataDirectory, "policy_rl.sha256")).Trim(),
                         int.Parse(File.ReadAllText(Path.Combine(dataDirectory, "policy_rl.spec")).Trim()));
            }
            else if (!KnownModels.TryGetValue(ModelName, out known)) throw new InvalidDataException($"unknown botml_model {ModelName}");
            SpecVersion = known.SpecVersion;
            DisplayVersion = ModelName;
            string manifestPath = Path.Combine(dataDirectory, $"manifest_{ModelName}.json");
            if (File.Exists(manifestPath))
            {
                using var manifest = System.Text.Json.JsonDocument.Parse(File.ReadAllText(manifestPath));
                if (manifest.RootElement.TryGetProperty("version", out var versionElement)) DisplayVersion = versionElement.GetString() ?? ModelName;
            }
            tierTable = TierParameters.LoadTable(Path.Combine(dataDirectory, $"tiers_{ModelName}.json"), out string tierVersion);
            TierTableVersion = tierVersion;
            (yawCenters, pitchCenters) = AngleBins.Load(Path.Combine(dataDirectory, $"bins_{ModelName}.json"));
            if (yawCenters.Length != TierRuntime.YawBins || pitchCenters.Length != TierRuntime.PitchBins)
                throw new InvalidDataException($"bins yaw {yawCenters.Length} pitch {pitchCenters.Length}");
            Model = new PolicyModel(Path.Combine(dataDirectory, $"policy_{ModelName}.onnx"), known.Sha256, intraOpThreads, FeatureCount);
            IntraOpThreads = Model.IntraOpThreads;
            AsyncInference = asyncInference;
            if (asyncInference) worker = new InferenceWorker(Model);
            LoadError = "";
            log.Write($"ml model loaded name={ModelName} version={DisplayVersion} feature_spec=v{SpecVersion} sha256={Model.Sha256} tiers={TierTableVersion} threads={IntraOpThreads} async={AsyncInference} {Model.DescribeGraph()}");
            // A live model switch (botml_model) can change the feature spec: rebuild the tier runtime and extractors
            // of every learned bot for the loaded spec (0.3.1 kept a null v2 extractor and threw in ExtractFeatures).
            foreach (var bot in BotsBySlot.Values.Where(bot => bot.IsMl)) MakeMl(bot, bot.TierIndex);
            return true;
        }
        catch (Exception error)
        {
            LoadError = $"{error.GetType().Name}: {error.Message}";
            DisposeModel();
            Spec = null;
            tierTable = null;
            log.Write($"ml load failed, ML control disabled (bots stay native): {LoadError}");
            return false;
        }
    }

    private void DisposeModel()
    {
        worker?.Dispose();
        worker = null;
        Model?.Dispose();
        Model = null;
    }

    public void Dispose() => DisposeModel();

    // ---- bot registry ----
    public ManagedBot? Find(int slot) => BotsBySlot.TryGetValue(slot, out var bot) ? bot : null;

    public void Forget(int slot)
    {
        BotsBySlot.Remove(slot);
        Telemetry.ForgetSlot(slot);
    }

    public ManagedBot Register(int slot, int userId, string name)
    {
        if (BotsBySlot.TryGetValue(slot, out var existing) && existing.UserId == userId) return existing;
        var bot = new ManagedBot { Slot = slot, UserId = userId, BaseName = TierMix.StripPrefix(name) };
        BotsBySlot[slot] = bot;
        Telemetry.Track(slot, "native");
        return bot;
    }

    public void MakeMl(ManagedBot bot, int tierIndex)
    {
        bot.TierIndex = tierIndex;
        bot.Degraded = false;
        var parameters = tierTable![TierMix.TierOrder[tierIndex]].Clone();
        // P5 experiment hook: scale the movement temperature (1.0 = the calibrated tier table).
        parameters.TemperatureMove *= MoveTemperatureScale;
        bot.Tier = new TierRuntime(parameters, yawCenters, pitchCenters) { SpecVersion = SpecVersion };
        if (!bot.Tier.PerceptionPortedTo(SpecVersion))
            log.Write($"tier {parameters.Name}: reaction delay / crosshair offset are not ported to feature spec v2; slot {bot.Slot} runs without them");
        bot.Extractor = new FeatureExtractor(Spec!, FreeForAll);
        bot.ExtractorV2 = SpecVersion >= 2 ? new FeatureExtractorV2(Spec!, FreeForAll, SpecVersion is 3 or 6, SpecVersion is 5 or 6) { Nav = navTables, StrictPerception = StrictPerception || SpecVersion >= 5 } : null;
        bot.PendingReset = true;
        Telemetry.Track(bot.Slot, bot.TierName);
    }

    // Fail closed: every learned bot goes back to native AI (used when the tick throws).
    public void DegradeAll(string reason)
    {
        foreach (var bot in BotsBySlot.Values.Where(bot => bot.IsMl && !bot.Degraded).ToList()) Degrade(bot, reason);
    }

    // ML switched off, model unloaded or hooks failed: release every lock so the bots play natively, and start each
    // bot's policy state fresh if control comes back.
    private void ReleaseAllMl()
    {
        foreach (var bot in BotsBySlot.Values.Where(bot => bot.IsMl))
        {
            releaseSlot(bot.Slot);
            bot.PendingReset = true;
        }
    }

    public void Degrade(ManagedBot bot, string reason)
    {
        if (!bot.IsMl || bot.Degraded) return;
        bot.Degraded = true;
        bot.DegradedReason = reason;
        releaseSlot(bot.Slot);
        Telemetry.Track(bot.Slot, "degraded");
        DegradeEvents++;
        log.Write($"ml degrade slot={bot.Slot} name={bot.BaseName} tier={bot.TierName} reason={reason}: bot returned to native AI");
    }

    // ---- events (game thread) ----
    public void OnSpawnEvent(int userId) => spawnEventUserIds.Add(userId);

    public void OnFire(int slot)
    {
        if (BotsBySlot.TryGetValue(slot, out var bot)) bot.FiredSinceTick = true;
    }

    // v2 inputs: every player's shots (sounds), deaths (kill feed), smoke and fire volumes.
    public void OnAnyFire(int userId) => firedUserIds.Add(userId);
    public void OnDeathEvent(int attackerUserId, int victimUserId, Vector3d victimOrigin, bool headshot) =>
        deathEvents.Add((attackerUserId, victimUserId, victimOrigin, headshot));
    public void OnSmoke(int entityId, Vector3d centre, bool started) { if (started) activeSmokes[entityId] = centre; else activeSmokes.Remove(entityId); RefreshVolumeLists(); }
    public void OnFireVolume(int entityId, Vector3d centre, bool started) { if (started) activeFires[entityId] = centre; else activeFires.Remove(entityId); RefreshVolumeLists(); }
    public void ClearVolumes() { activeSmokes.Clear(); activeFires.Clear(); RefreshVolumeLists(); }

    private void RefreshVolumeLists()
    {
        smokeList.Clear();
        smokeList.AddRange(activeSmokes.Values);
        fireList.Clear();
        fireList.AddRange(activeFires.Values);
    }

    public void OnHitBy(int victimSlot, int attackerUserId)
    {
        if (BotsBySlot.TryGetValue(victimSlot, out var bot)) bot.HitAttackersSinceTick.Add(attackerUserId);
    }

    public void OnDamage(int victimSlot, double damage)
    {
        if (BotsBySlot.TryGetValue(victimSlot, out var bot)) bot.DamageSinceTick += damage;
    }

    public RolloutRecorder? Recorder { get; set; }

    public void OnRewardHit(int attackerSlot, int victimSlot, float damage)
    {
        if (BotsBySlot.TryGetValue(attackerSlot, out var attacker) && attacker.IsMl && attackerSlot != victimSlot) attacker.RewardDamageDealt += damage;
        if (BotsBySlot.TryGetValue(victimSlot, out var victim) && victim.IsMl) victim.RewardDamageTaken += damage;
    }

    public void OnRewardKill(int attackerSlot) { if (BotsBySlot.TryGetValue(attackerSlot, out var attacker) && attacker.IsMl) attacker.RewardKills += 1; }

    public void OnDeath(int victimSlot)
    {
        if (!BotsBySlot.TryGetValue(victimSlot, out var bot) || !bot.IsMl) return;
        if (Recorder != null && !bot.Degraded)
        {
            Recorder.Write(bot.Slot, bot.LifeSerial, serverTick, ReadOnlySpan<float>.Empty, ReadOnlySpan<float>.Empty, 0f, 0f, -1, -1, 0, 0, 0, true,
                bot.RewardKills, bot.RewardDamageDealt, bot.RewardDamageTaken);
            bot.RewardKills = bot.RewardDamageDealt = bot.RewardDamageTaken = 0;
        }
        ResetLife(bot);
    }

    private void ResetLife(ManagedBot bot)
    {
        bot.LastProgressTick = serverTick;
        Array.Clear(bot.Hidden);
        bot.Tier?.Reset(random.NextDouble(), random.NextDouble());
        bot.LifeSerial++;
        bot.RayTicks = 0;
        bot.CommandedYaw = bot.CommandedPitch = float.NaN;
        Telemetry.ResetDetectors(bot.Slot);
    }

    // ---- per tick ----
    public void Tick(int tick, IBotControllerApi api)
    {
        serverTick = tick;
        if (!Driving)
        {
            if (!releasedWhileIdle) ReleaseAllMl();
            releasedWhileIdle = true;
            return;
        }
        releasedWhileIdle = false;
        long start = Stopwatch.GetTimestamp();
        TakeSnapshots();

        // Async: apply what the worker finished for the previous tick before extracting this tick's features.
        if (AsyncInference && worker != null)
        {
            var finished = worker.TryCollect();
            if (finished != null) ApplyJob(finished, api);
            else if (worker.Busy) LateTicks++;
        }

        FeatureCost.Begin();
        headLosCache.Clear();
        tickBots.Clear();
        foreach (var bot in BotsBySlot.Values)
        {
            if (!bot.IsMl || bot.Degraded) continue;
            if (!pawnsByUserId.TryGetValue(bot.UserId, out var pawn) || !snapshotsByUserId.TryGetValue(bot.UserId, out var own) || !own.Alive)
            {
                bot.WasAlive = false;
                continue;
            }
            bool spawned = bot.PendingReset || !bot.WasAlive || spawnEventUserIds.Contains(bot.UserId);
            if (spawned)
            {
                ResetLife(bot);
                bot.PendingReset = false;
                if (!spawnedIds.Contains(bot.UserId)) spawnedIds.Add(bot.UserId);
            }
            else if (serverTick - bot.LastProgressTick > StallTicks)
            {
                StallEvents++;
                Degrade(bot, $"no_action_applied_for_{StallTicks}_ticks");
                continue;
            }
            bot.WasAlive = true;
            ExtractFeatures(bot, own, pawn);
            tickBots.Add(bot);
        }
        FeatureCost.End();

        if (tickBots.Count > 0)
        {
            if (AsyncInference && worker != null)
            {
                if (!worker.Busy)
                {
                    var job = asyncJobs[asyncJobIndex];
                    asyncJobIndex ^= 1;
                    FillJob(job, tickBots);
                    worker.Submit(job);
                }
            }
            else
            {
                FillJob(syncJob, tickBots);
                syncJob.Run(Model!);
                ApplyJob(syncJob, api);
            }
        }

        foreach (var bot in BotsBySlot.Values)
        {
            bot.FiredSinceTick = false;
            bot.DamageSinceTick = 0;
            bot.HitAttackersSinceTick.Clear();
        }
        spawnEventUserIds.Clear();
        firedUserIds.Clear();
        deathEvents.Clear();
        spawnedIds.Clear();

        double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (tickBots.Count > 0)
        {
            TickCost.Record(elapsed);
            TicksRun++;
            statusWindow.Add(elapsed);
            if (statusWindow.Count >= 1024) RollStatusWindow();
            CheckBudget(elapsed);
        }
        TelemetryCost.Begin();
        ObserveNatives();
        TelemetryCost.End();
    }

    public readonly TickCostMeter TelemetryCost = new();

    // Same visibility telemetry for stock bots (and degraded ML bots), from snapshots plus a few engine traces.
    private void ObserveNatives()
    {
        double now = Server.CurrentTime;
        foreach (var bot in BotsBySlot.Values)
        {
            if (bot.IsMl && !bot.Degraded) continue;
            if (!snapshotsByUserId.TryGetValue(bot.UserId, out var own) || !own.Alive || !pawnsByUserId.TryGetValue(bot.UserId, out var pawn)) continue;
            var ownEye = own.Eye();
            PlayerSnapshot? nearest = null;
            double nearestDistance = double.MaxValue;
            bool inView = false;
            double onsetError = double.NaN;
            foreach (var other in allSnapshots.Where(other => other.Alive && other.PlayerId != own.PlayerId && (FreeForAll || other.Team != own.Team))
                         .OrderBy(other => (other.Eye() - ownEye).Length()))
            {
                double distance = (other.Eye() - ownEye).Length();
                if (nearest == null) { nearest = other; nearestDistance = distance; }
                if (inView || distance > 3500) break;
                var (bearing, elevation) = RelativeAngles(own, other);
                if (Math.Abs(bearing) > FeatureSpec.FovHalfHorizontalDegrees || Math.Abs(elevation) > FeatureSpec.FovHalfVerticalDegrees) continue;
                if (SegmentClear(ownEye, other.Eye(), pawn) || SegmentClear(ownEye, other.Chest(), pawn))
                {
                    inView = true;
                    onsetError = Math.Sqrt(bearing * bearing + elevation * elevation);
                }
            }
            bool nearEnemy = nearest != null && nearestDistance < MlTelemetry.HiddenAlignMaxDistance;
            bool hiddenAligned = false;
            if (nearEnemy)
            {
                var (bearing, elevation) = RelativeAngles(own, nearest!);
                if (Math.Sqrt(bearing * bearing + elevation * elevation) < MlTelemetry.HiddenAlignDegrees)
                    hiddenAligned = !SegmentClear(ownEye, nearest!.Eye(), pawn) && !SegmentClear(ownEye, nearest!.Chest(), pawn);
            }
            var track = Telemetry.Track(bot.Slot, bot.Degraded ? "degraded" : "native");
            Telemetry.OnVisibility(track, inView, onsetError, now);
            int clipSize = Spec!.MaxClip(own.ItemDefinitionIndex);
            Telemetry.OnAliveTick(track, nearEnemy, hiddenAligned, clipSize > 0 && own.ClipAmmo == 0);
        }
    }

    private static (double Bearing, double Elevation) RelativeAngles(PlayerSnapshot own, PlayerSnapshot other)
    {
        var offset = other.Eye() - own.Eye();
        double bearing = FeatureExtractor.WrapDegrees(Math.Atan2(offset.Y, offset.X) * 180.0 / Math.PI - own.Yaw);
        double elevation = Math.Atan2(offset.Z, Math.Sqrt(offset.X * offset.X + offset.Y * offset.Y)) * 180.0 / Math.PI + own.Pitch;
        return (bearing, elevation);
    }

    private bool SegmentClear(Vector3d start, Vector3d end, CCSPlayerPawn ignore)
    {
        double length = (end - start).Length();
        return (1.0 - TraceFraction(start, end, ignore)) * length <= FeatureSpec.LosToleranceUnits;
    }

    private void RollStatusWindow()
    {
        if (statusWindow.Count == 0) return;
        statusWindow.Sort();
        StatusP50 = statusWindow[statusWindow.Count / 2];
        StatusP99 = statusWindow[Math.Min(statusWindow.Count - 1, (int)(statusWindow.Count * 0.99))];
        statusWindow.Clear();
    }

    public int BudgetGraceTicks = 640;
    public bool DegradeOnBudget = true;
    public double MoveTemperatureScale = 1.0;

    private void CheckBudget(double elapsedMilliseconds)
    {
        if (BudgetGraceTicks > 0) { BudgetGraceTicks--; return; }
        if (!DegradeOnBudget) return;
        overBudgetRun = elapsedMilliseconds > TickCostLimitMilliseconds ? overBudgetRun + 1 : 0;
        if (overBudgetRun < TickCostLimitRun) return;
        overBudgetRun = 0;
        // Shed the weakest-tier bot first (avg, then 20k, 25k, pro), highest slot first.
        var victim = BotsBySlot.Values.Where(bot => bot.IsMl && !bot.Degraded).OrderByDescending(bot => bot.TierIndex).ThenByDescending(bot => bot.Slot).FirstOrDefault();
        if (victim != null) Degrade(victim, $"tick_cost_over_{TickCostLimitMilliseconds}ms_for_{TickCostLimitRun}_ticks");
    }

    private void TakeSnapshots()
    {
        snapshotsByUserId.Clear();
        pawnsByUserId.Clear();
        allSnapshots.Clear();
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsValid || controller.IsHLTV || controller.TeamNum < 2) continue;
            int userId = controller.UserId ?? (1000 + controller.Slot);
            var pawn = controller.PlayerPawn.Value;
            var snapshot = new PlayerSnapshot { PlayerId = userId, Team = controller.TeamNum, Money = controller.InGameMoneyServices?.Account ?? 0 };
            bool alive = pawn != null && pawn.IsValid && pawn.LifeState == (byte)LifeState_t.LIFE_ALIVE && pawn.Health > 0;
            snapshot.Alive = alive;
            if (alive) ReadPawn(pawn!, snapshot);
            alive = snapshot.Alive;
            bool wasAlive = aliveByUserId.TryGetValue(userId, out bool previous) && previous;
            if (alive && (!wasAlive || spawnEventUserIds.Contains(userId)) && !spawnedIds.Contains(userId)) spawnedIds.Add(userId);
            aliveByUserId[userId] = alive;
            snapshotsByUserId[userId] = snapshot;
            if (alive) pawnsByUserId[userId] = pawn!;
            allSnapshots.Add(snapshot);
        }
    }

    private static void ReadPawn(CCSPlayerPawn pawn, PlayerSnapshot snapshot)
    {
        var origin = pawn.AbsOrigin;
        if (origin == null) { snapshot.Alive = false; return; }
        snapshot.Origin = new Vector3d(origin.X, origin.Y, origin.Z);
        var velocity = pawn.AbsVelocity;
        snapshot.Velocity = new Vector3d(velocity.X, velocity.Y, velocity.Z);
        var angles = pawn.EyeAngles;
        snapshot.Pitch = angles.X;
        snapshot.Yaw = angles.Y;
        snapshot.Health = pawn.Health;
        snapshot.Armor = pawn.ArmorValue;
        snapshot.HasHelmet = pawn.ItemServices?.As<CCSPlayer_ItemServices>().HasHelmet ?? false;
        snapshot.DuckAmount = pawn.MovementServices?.As<CCSPlayer_MovementServices>().DuckAmount ?? 0f;
        snapshot.IsWalking = pawn.IsWalking;
        snapshot.IsAirborne = !pawn.GroundEntity.IsValid;
        snapshot.IsScoped = pawn.IsScoped;
        snapshot.ShotsFired = pawn.ShotsFired;
        snapshot.FlashDuration = pawn.FlashDuration;
        snapshot.Spotted = pawn.EntitySpottedState.Spotted;
        var weapon = pawn.WeaponServices?.ActiveWeapon.Value;
        if (weapon != null && weapon.IsValid)
        {
            snapshot.ItemDefinitionIndex = weapon.AttributeManager.Item.ItemDefinitionIndex;
            snapshot.ClipAmmo = weapon.Clip1;
        }
        else
        {
            snapshot.ItemDefinitionIndex = -1;
            snapshot.ClipAmmo = 0;
        }
    }

    private double TraceFraction(Vector3d start, Vector3d end, CCSPlayerPawn ignore)
    {
        traceStart ??= new Vector(0f, 0f, 0f);
        traceEnd ??= new Vector(0f, 0f, 0f);
        traceStart.X = (float)start.X; traceStart.Y = (float)start.Y; traceStart.Z = (float)start.Z;
        traceEnd.X = (float)end.X; traceEnd.Y = (float)end.Y; traceEnd.Z = (float)end.Z;
        TracesThisWindow++;
        return CounterStrikeSharp.API.Modules.Utils.Trace.TraceEndShape(traceStart, traceEnd, ignore, traceOptions).Fraction;
    }

    private void ExtractFeatures(ManagedBot bot, PlayerSnapshot own, CCSPlayerPawn pawn)
    {
        var extractor = bot.Extractor!;
        var tickInput = new TickInput
        {
            Tick = serverTick,
            Own = own,
            Others = allSnapshots,
            SpawnedIds = spawnedIds,
            OwnFired = bot.FiredSinceTick,
            OwnDamageTaken = bot.DamageSinceTick,
        };
        if (SpecVersion >= 2)
        {
            tickInput.HitsOnOwn = bot.HitAttackersSinceTick;
            tickInput.FiredIds = firedUserIds;
            tickInput.Deaths = deathEvents;
            tickInput.Smokes = smokeList;
            tickInput.Fires = fireList;
        }
        if (SpecVersion >= 2)
        {
            bot.ExtractorV2 ??= new FeatureExtractorV2(Spec!, FreeForAll, SpecVersion is 3 or 6, SpecVersion is 5 or 6) { Nav = navTables, StrictPerception = StrictPerception || SpecVersion >= 5 };
            bot.ExtractorV2.TraceRequests(tickInput, segments, rays);
        }
        else extractor.TraceRequests(tickInput, segments, rays);
        enemyLos.Clear();
        foreach (var segment in segments)
        {
            bool clear;
            // Eye-to-eye segments are the same line from both ends: trace each pair once per tick (players are not hit).
            long pairKey = segment.IsHead ? PairKey(own.PlayerId, segment.EnemyId) : -1;
            if (pairKey >= 0 && ShareHeadLos && headLosCache.TryGetValue(pairKey, out bool cached)) { clear = cached; SharedHeadTraces++; }
            else
            {
                double length = (segment.End - segment.Start).Length();
                double fraction = TraceFraction(segment.Start, segment.End, pawn);
                clear = (1.0 - fraction) * length <= FeatureSpec.LosToleranceUnits;
                if (pairKey >= 0 && ShareHeadLos) headLosCache[pairKey] = clear;
            }
            var previous = enemyLos.TryGetValue(segment.EnemyId, out var pair) ? pair : (false, false);
            enemyLos[segment.EnemyId] = segment.IsHead ? (clear, previous.Item2) : (previous.Item1, clear);
        }
        // Ray stride 2: eye rays and knee rays are refreshed on alternate ticks (each at most one tick old); a new life
        // traces all 16.
        bool traceAllRays = RayStride <= 1 || bot.RayTicks == 0;
        bool eyeTick = ((serverTick + bot.Slot) & 1) == 0;
        for (int rayIndex = 0; rayIndex < FeatureSpec.RayCount; rayIndex++)
        {
            bool isEyeRay = rayIndex < 8;
            if (!traceAllRays && isEyeRay != eyeTick) continue;
            var ray = rays[rayIndex];
            var end = new Vector3d(ray.Origin.X + ray.Direction.X * FeatureSpec.RayMaxDistance, ray.Origin.Y + ray.Direction.Y * FeatureSpec.RayMaxDistance, ray.Origin.Z);
            bot.RayDistances[rayIndex] = TraceFraction(ray.Origin, end, pawn) * FeatureSpec.RayMaxDistance;
        }
        bot.RayTicks++;
        var rayDistances = bot.RayDistances;
        if (SpecVersion >= 2)
        {
            bot.ExtractorV2 ??= new FeatureExtractorV2(Spec!, FreeForAll, SpecVersion is 3 or 6, SpecVersion is 5 or 6) { Nav = navTables, StrictPerception = StrictPerception || SpecVersion >= 5 };
            bot.ExtractorV2.HearRadiusCap = HearRadiusCap;
            bot.ExtractorV2.HearMinVolume = HearMinVolume;
            long storedBefore = bot.ExtractorV2.SoundsStored;
            bot.ExtractorV2.Step(tickInput, enemyLos, rayDistances, bot.Features);
            SoundsHeard += bot.ExtractorV2.SoundsStored - storedBefore;
        }
        else extractor.Step(tickInput, enemyLos, rayDistances, bot.Features, bot.SlotEnemyIds);
        for (int index = 0; index < FeatureCount; index++) bot.RawFeatures[index] = bot.Features[index];
        bot.Tier!.Perceive(bot.RawFeatures, bot.Perceived);
        bot.ForwardEyeRay = rayDistances[0];
        ObserveVisibility(bot, own);
    }

    // Telemetry inputs from the raw (not tier-perceived) features: in-view LOS, onset crosshair error, hidden alignment.
    private void ObserveVisibility(ManagedBot bot, PlayerSnapshot own)
    {
        bool inView = false;
        double onsetError = double.NaN;
        bool nearEnemy = false, hiddenAligned = false;
        bool specTwo = SpecVersion >= 2;
        int ownBlock = specTwo ? FeatureExtractorV2.OwnBlockSize : FeatureSpec.OwnBlockSize;
        int slotSize = specTwo ? FeatureExtractorV2.EnemyBlockSize : FeatureSpec.EnemyBlockSize;
        int bearingSinOffset = specTwo ? FeatureExtractorV2.SlotBearingSin : FeatureSpec.SlotBearingSin;
        int bearingCosOffset = specTwo ? FeatureExtractorV2.SlotBearingCos : FeatureSpec.SlotBearingCos;
        int elevationOffset = specTwo ? FeatureExtractorV2.SlotElevationHead : FeatureSpec.SlotElevationHead;
        int distanceOffset = specTwo ? FeatureExtractorV2.SlotDistance : FeatureSpec.SlotDistance;
        int losHeadOffset = specTwo ? FeatureExtractorV2.SlotLosHead : FeatureSpec.SlotLosHead;
        int losChestOffset = specTwo ? FeatureExtractorV2.SlotLosChest : FeatureSpec.SlotLosChest;
        for (int slot = 0; slot < FeatureSpec.EnemySlots; slot++)
        {
            int slotBase = ownBlock + slot * slotSize;
            if (bot.Features[slotBase] < 0.5f) break;
            double bearing = Math.Atan2(bot.Features[slotBase + bearingSinOffset], bot.Features[slotBase + bearingCosOffset]) * 180.0 / Math.PI;
            double elevation = bot.Features[slotBase + elevationOffset] * FeatureSpec.ElevationScaleDegrees;
            bool los = bot.Features[slotBase + losHeadOffset] > 0.5f || bot.Features[slotBase + losChestOffset] > 0.5f;
            double distance = bot.Features[slotBase + distanceOffset] * FeatureSpec.DistanceScale;
            double crosshairError = Math.Sqrt(bearing * bearing + elevation * elevation);
            if (los && Math.Abs(bearing) <= FeatureSpec.FovHalfHorizontalDegrees && Math.Abs(elevation) <= FeatureSpec.FovHalfVerticalDegrees && !inView)
            {
                inView = true;
                onsetError = crosshairError;
                bot.InViewBearing = bearing;
                bot.InViewElevation = elevation;
            }
            if (slot == 0 && distance < MlTelemetry.HiddenAlignMaxDistance)
            {
                nearEnemy = true;
                hiddenAligned = !los && crosshairError < MlTelemetry.HiddenAlignDegrees;
            }
        }
        if (!inView) bot.InViewBearing = bot.InViewElevation = double.NaN;
        bot.EnemyInView = inView;
        bot.OnsetCrosshairDegrees = onsetError;
        bot.NearEnemy = nearEnemy;
        bot.HiddenAligned = hiddenAligned;
        var track = Telemetry.Track(bot.Slot, bot.TierName);
        Telemetry.OnVisibility(track, inView, onsetError, Server.CurrentTime);
        int clipSize = Spec!.MaxClip(own.ItemDefinitionIndex);
        Telemetry.OnAliveTick(track, nearEnemy, hiddenAligned, clipSize > 0 && own.ClipAmmo == 0);
    }

    private void FillJob(InferenceJob job, List<ManagedBot> bots)
    {
        int count = bots.Count;
        job.EnsureCapacity(count);
        job.Bots = count;
        job.SubmittedTick = serverTick;
        job.BotKeys.Clear();
        int hiddenStride = count * PolicyModel.HiddenSize;
        for (int botIndex = 0; botIndex < count; botIndex++)
        {
            var bot = bots[botIndex];
            job.BotKeys.Add((bot.Slot, bot.LifeSerial));
            for (int index = 0; index < FeatureCount; index++)
                job.Features[botIndex * FeatureCount + index] = (float)bot.Perceived[index];
            job.MapIds[botIndex] = MapId;
            job.Intent[botIndex] = (float)bot.Tier!.Intent;
            bot.Tier.FillPreviousAction(job.PreviousAction.AsSpan(botIndex * PolicyModel.PreviousActionSize, PolicyModel.PreviousActionSize));
            job.AnchorScale[botIndex] = (float)bot.Tier.Parameters.AimAnchorScale;
            job.WeaponIds[botIndex] = snapshotsByUserId.TryGetValue(bot.UserId, out var weaponOwner) ? WeaponVocabulary.Index(weaponOwner.ItemDefinitionIndex) : 0;
            for (int layer = 0; layer < PolicyModel.HiddenLayers; layer++)
                Array.Copy(bot.Hidden, layer * PolicyModel.HiddenSize, job.Hidden, layer * hiddenStride + botIndex * PolicyModel.HiddenSize, PolicyModel.HiddenSize);
        }
    }

    private void ApplyJob(InferenceJob job, IBotControllerApi api)
    {
        if (job.Error != null)
        {
            InferenceErrors++;
            if (InferenceErrors <= 5) log.Write($"ml inference error: {job.Error}");
            return;
        }
        InferenceCost.Record(job.Outputs.InferenceMilliseconds);
        var outputs = job.Outputs;
        int count = job.Bots;
        int hiddenStride = count * PolicyModel.HiddenSize;
        for (int botIndex = 0; botIndex < count; botIndex++)
        {
            var (slot, lifeSerial) = job.BotKeys[botIndex];
            if (!BotsBySlot.TryGetValue(slot, out var bot) || !bot.IsMl || bot.Degraded || bot.LifeSerial != lifeSerial) continue;
            if (!pawnsByUserId.TryGetValue(bot.UserId, out var pawn) || !snapshotsByUserId.TryGetValue(bot.UserId, out var own) || !own.Alive) continue;
            for (int layer = 0; layer < PolicyModel.HiddenLayers; layer++)
                Array.Copy(outputs.HiddenOut, layer * hiddenStride + botIndex * PolicyModel.HiddenSize, bot.Hidden, layer * PolicyModel.HiddenSize, PolicyModel.HiddenSize);
            CopyRow(outputs.YawLogits, botIndex, yawLogits);
            CopyRow(outputs.PitchLogits, botIndex, pitchLogits);
            CopyRow(outputs.MoveLogits, botIndex, moveLogits);
            CopyRow(outputs.ButtonLogits, botIndex, buttonLogits);
            CopyRow(outputs.IntentLogits, botIndex, intentLogits);
            for (int index = 0; index < uniforms.Length; index++) uniforms[index] = random.NextDouble();
            float intentIn = (float)bot.Tier!.Intent;
            var action = bot.Tier!.Act(yawLogits, pitchLogits, moveLogits, buttonLogits, intentLogits, uniforms);
            ApplyAction(bot, own, pawn, action);
            if (Recorder != null)
            {
                int buttonBits = (action.ModelFire ? 1 : 0) | (action.Jump ? 2 : 0) | (action.Crouch ? 4 : 0) | (action.Walk ? 8 : 0) | (action.Attack2 ? 16 : 0) | (action.Reload ? 32 : 0);
                int featureOffset = botIndex * FeatureCount;
                Recorder.Write(bot.Slot, bot.LifeSerial, serverTick, job.Features.AsSpan(featureOffset, FeatureCount),
                    job.PreviousAction.AsSpan(botIndex * PolicyModel.PreviousActionSize, PolicyModel.PreviousActionSize), intentIn, job.AnchorScale[botIndex],
                    action.YawBin, action.PitchBin, action.ModelMoveClass, buttonBits, (int)action.IntentNext, false,
                    bot.RewardKills, bot.RewardDamageDealt, bot.RewardDamageTaken);
                bot.RewardKills = bot.RewardDamageDealt = bot.RewardDamageTaken = 0;
            }
        }
    }

    private static void CopyRow(float[] source, int row, double[] destination)
    {
        int width = destination.Length;
        for (int index = 0; index < width; index++) destination[index] = source[row * width + index];
    }

    private void ApplyAction(ManagedBot bot, PlayerSnapshot own, CCSPlayerPawn pawn, in TierAction action)
    {
        CheckReadback(bot, own);
        var driver = driverForSlot(bot.Slot);
        if (!driver.AcquireNativeLock())
        {
            // No lock means native AI still drives this bot, so it is not standing still.
            bot.LastProgressTick = serverTick;
            if (bot.ControlledTicks == 0 && serverTick % 320 == 0) log.Write($"ml lock failed slot={bot.Slot}");
            return;
        }
        double baseYaw = own.Yaw, basePitch = own.Pitch;
        if (!float.IsNaN(bot.ViewOverrideYaw))
        {
            baseYaw = bot.ViewOverrideYaw;
            basePitch = bot.ViewOverridePitch;
            bot.ViewOverrideYaw = bot.ViewOverridePitch = float.NaN;
        }
        float yaw = (float)FeatureExtractor.WrapDegrees(baseYaw + action.DeltaYaw);
        float pitch = (float)Math.Clamp(basePitch + action.DeltaPitch, -89.0, 89.0);
        int forward = action.MoveClass / 3 - 1, left = action.MoveClass % 3 - 1;
        ulong buttons = 0;
        if (action.Fire) buttons |= InputButtons.Attack;
        if (action.Jump) buttons |= InputButtons.Jump;
        if (action.Crouch) buttons |= InputButtons.Duck;
        if (action.Walk) buttons |= InputButtons.Walk;
        if (action.Attack2) buttons |= InputButtons.Attack2;
        if (action.Reload) buttons |= InputButtons.Reload;
        var command = new BotCommand { Pitch = pitch, Yaw = yaw, ForwardMove = forward, LeftMove = left, Buttons = buttons };
        if (driver.Apply(command, pawn.Handle)) bot.LastProgressTick = serverTick;
        bot.CommandedYaw = yaw;
        bot.CommandedPitch = pitch;
        bot.ControlledTicks++;
        var track = Telemetry.Track(bot.Slot, bot.TierName);
        float speed = (float)Math.Sqrt(own.Velocity.X * own.Velocity.X + own.Velocity.Y * own.Velocity.Y);
        Telemetry.OnControlledTick(track, action.MoveClass != 4, speed, bot.ForwardEyeRay, bot.EnemyInView, action.DeltaYaw);
        Telemetry.OnMovement(track, speed, action.MoveClass != bot.LastMoveClass);
        bot.LastMoveClass = action.MoveClass;
        Telemetry.OnAim(track, bot.InViewBearing, bot.InViewElevation, action.DeltaYaw, action.DeltaPitch, action.Fire);
        if (bot.DebugTicksLeft > 0)
        {
            bot.DebugTicksLeft--;
            int slotBase = FeatureSpec.OwnBlockSize;
            log.Write($"debug slot={bot.Slot} tier={bot.TierName} tick={serverTick} yaw={own.Yaw:F2} pitch={own.Pitch:F2} " +
                      $"e0_present={bot.Features[slotBase]:F0} e0_bearing={Math.Atan2(bot.Features[slotBase + 1], bot.Features[slotBase + 2]) * 180 / Math.PI:F2} " +
                      $"e0_elev_head={bot.Features[slotBase + 3] * 45:F2} e0_dist={bot.Features[slotBase + 5] * 2048:F0} e0_los={bot.Features[slotBase + 9]:F0}{bot.Features[slotBase + 10]:F0} " +
                      $"e0_vis={bot.Features[slotBase + 11] * 128:F0} perceived_bearing={Math.Atan2(bot.Perceived[slotBase + 1], bot.Perceived[slotBase + 2]) * 180 / Math.PI:F2} " +
                      $"perceived_los={bot.Perceived[slotBase + 9]:F0}{bot.Perceived[slotBase + 10]:F0} d_yaw={action.DeltaYaw:F3} d_pitch={action.DeltaPitch:F3} " +
                      $"move={action.MoveClass} fire={(action.Fire ? 1 : 0)} intent={bot.Tier!.Intent:F0} speed={speed:F0} ray0={bot.ForwardEyeRay:F0} clip={own.ClipAmmo}");
        }
    }

    // BotController exposes no hook status through its API, so verify the control path functionally: one tick after a
    // view command the pawn's eye angles must equal it. Disables ML control (one log line) if most samples are off.
    private void CheckReadback(ManagedBot bot, PlayerSnapshot own)
    {
        if (readbackSamples >= ReadbackSampleTicks || float.IsNaN(bot.CommandedYaw)) return;
        double yawError = Math.Abs(FeatureExtractor.WrapDegrees(own.Yaw - bot.CommandedYaw));
        double pitchError = Math.Abs(own.Pitch - bot.CommandedPitch);
        readbackSamples++;
        if (yawError > ReadbackToleranceDegrees || pitchError > ReadbackToleranceDegrees) readbackBad++;
        if (readbackSamples < ReadbackSampleTicks) return;
        double badShare = (double)readbackBad / readbackSamples;
        if (badShare > 0.5)
        {
            HooksOk = false;
            HooksStatus = $"view_readback_failed bad={readbackBad}/{readbackSamples}";
            if (!hooksDisabledLogged)
            {
                hooksDisabledLogged = true;
                log.Write($"ml disabled: BotController control path not working ({HooksStatus}); every bot returned to native AI");
            }
            foreach (var managed in BotsBySlot.Values.Where(managed => managed.IsMl)) releaseSlot(managed.Slot);
        }
        else HooksStatus = $"ok view_readback_bad={readbackBad}/{readbackSamples}";
    }

    public void ResetReadback()
    {
        readbackSamples = readbackBad = 0;
        HooksOk = true;
        HooksStatus = "unverified";
        hooksDisabledLogged = false;
    }

    public void SetFreeForAll(bool freeForAll)
    {
        if (freeForAll == FreeForAll) return;
        FreeForAll = freeForAll;
        foreach (var bot in BotsBySlot.Values.Where(bot => bot.IsMl))
        {
            bot.Extractor = new FeatureExtractor(Spec!, freeForAll);
            bot.ExtractorV2 = SpecVersion >= 2 ? new FeatureExtractorV2(Spec!, freeForAll, SpecVersion is 3 or 6, SpecVersion is 5 or 6) { Nav = navTables, StrictPerception = StrictPerception || SpecVersion >= 5 } : null;
            bot.PendingReset = true;
        }
    }

    public string DescribeCosts() =>
        $"ml_tick[{TickCost.DescribeWindowAndReset()}] features[{FeatureCost.DescribeWindowAndReset()}] inference[{InferenceCost.DescribeWindowAndReset()}] " +
        $"traces={TracesThisWindow} shared_head_traces={SharedHeadTraces} ray_stride={RayStride} late_ticks={LateTicks} degrade_events={DegradeEvents} stall_events={StallEvents} inference_errors={InferenceErrors}";
}
