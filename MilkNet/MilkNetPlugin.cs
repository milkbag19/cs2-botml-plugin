using System.Diagnostics;
using BotControllerApi;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Core.Attributes;
using CounterStrikeSharp.API.Core.Capabilities;
using CounterStrikeSharp.API.Modules.Commands;
using CounterStrikeSharp.API.Modules.Cvars;
using CounterStrikeSharp.API.Modules.Entities.Constants;
using CounterStrikeSharp.API.Modules.Timers;
using CounterStrikeSharp.API.Modules.Utils;

namespace MilkNet;

// Learned-bot plugin: drives bots through XBribo/CS2-Bot-Controller's IBotControllerApi (PlayerRunCommand usercmd
// injection). P4 adds the learned runtime (MlController: features, ONNX, tiers, mix, safety, telemetry).
// Cvars: milknet_ml 0|1, milknet_mix "pro:10,25k:15,20k:25,avg:50", milknet_mix_counts "1,2,3,4" (overrides the mix and
// fixes the number of ML bots), milknet_ml_quota -1|N, milknet_min_pro 1, milknet_prefix 1, milknet_rebalance 1,
// milknet_infer_threads 1|2, milknet_infer_async 0|1, milknet_telemetry_seconds 60, milknet_autodifficulty_fix 1,
// milknet_welcome "<chat line>", milknet_welcome_interval 600.
// Server settings: if game/csgo/cfg/milknet_server.cfg exists it is exec'd 1 s after every map start (and on load), so the
// plugin's settings do not depend on any other cfg file. Tier assignment waits until it has run.
// Server console commands:
//   milknet_status                       signatures/hooks, tick ms p50/p99, bots per tier, model sha (also milknet_status.json)
//   milknet_traceprobes [map]            engine-vs-mesh LOS agreement on data/trace_probes_<map>.json
//   milknet_ml_reload                    reload model, spec and tier table (threads/async from the cvars)
//   milknet_telemetry [reset]            per-tier telemetry now
//   milknet_selftest                     scripted actuator test on every alive bot (results in milknet.log)
//   milknet_subtick_test <slot>          record a controlled bot, replay it with injected sub-tick jump presses
//   milknet_soak <bots> [status_s]       drive <bots> bots with the stand-in policy; per-interval status lines
//   milknet_soak_stop | milknet_release  stop driving and release every lock/token
//   milknet_keepalive <strategy|off>     bots-only round keeper (firstconnected|terminate|flags)
//   milknet_roundfix <strategy>          apply one round-keeper strategy now
//   milknet_rules                        print the game-rules flags behind the bots-only freeze
//   milknet_mixcfg <cfg|off> [delay_s]   exec a cfg after every map start (interim stock-tier mix)
//   milknet_tierstats [reset]            per-bot K/D, HS%, accuracy, reaction probe
//   milknet_profiles                     BotController per-bot profile readback (skill, reaction, difficulty)
//   milknet_loadout <weapon|off>         knife + this weapon on every bot spawn (fixed-weapon measurements)
//   milknet_pin_scores <0|1>             hold bot scores at 0 so auto-difficulty never demotes them (bots-only)
//   milknet_tierdump <seconds>           log tier stats periodically
//   milknet_tierprobe <0|1>              reaction-time probe on/off
[MinimumApiVersion(305)]
public sealed class MilkNetPlugin : BasePlugin
{
    public override string ModuleName => "MilkNet";
    public override string ModuleVersion => "0.6.0";
    public override string ModuleAuthor => "milknet";

    private static readonly PluginCapability<IBotControllerApi> BotControllerCapability = new("botcontroller:api");

    private IBotControllerApi? controllerApi;
    private MilkNetLog? log;
    private readonly Dictionary<int, BotDriver> driversBySlot = new();
    private SelfTest? selfTest;
    private SubtickTest? subtickTest;
    private readonly SoakPolicy soakPolicy = new();
    private readonly TierStats tierStats = new();
    private readonly TickCostMeter controlCost = new();
    private readonly TickCostMeter probeCost = new();
    // BotController API calls only (driver.Apply), i.e. what the learned policy will add on top of inference + features.
    private readonly TickCostMeter actuationCost = new();
    private long lastTickTimestamp;

    private int soakBotCount;
    private int soakStatusSeconds = 60;
    private DateTime soakStartedUtc;
    private readonly HashSet<int> soakSlots = new();
    private long soakControlledKills, soakControlledDeaths, soakNativeKills, soakNativeDeaths;
    private long weaponFireEvents, jumpEvents;
    private bool tierProbeEnabled = true;
    private int tierDumpSeconds;
    private int serverTick;

    private string keepAliveStrategy = "flags";
    private float stuckSinceTime = -1f;
    private long keepAliveInterventions;
    private long botRespawnInterventions;
    private readonly Dictionary<int, float> deadSinceBySlot = new();

    private bool pinBotScores;
    private long scoreResets;
    private readonly Dictionary<string, float> firstSkillByBot = new();
    private long profileDriftEvents;
    private string? forcedLoadout;
    private DmLoadout? dmLoadout;
    private long soundsWindowStart, soundsWindowStartTick;
    private string currentMapName = "";
    private long loadoutsGiven;
    private string? mixConfigName;
    private float mixConfigDelaySeconds = 8f;
    private string currentMap = "";
    private int mapStarts;

    // ---- P4 learned runtime ----
    public FakeConVar<int> MlEnabledCvar = new("milknet_ml", "learned-bot control on (1) or off (0)", 1);
    public FakeConVar<int> StrictPerceptionCvar = new("milknet_strict_perception", "learned bots get no hidden-player information (kill feed without unseen positions, sounds only when audible when made)", 1);
    public FakeConVar<int> HearRadiusCvar = new("milknet_hear_radius", "learned bots drop sounds farther than this (units; 0 = natural game ranges)", 0);
    public FakeConVar<float> HearMinVolumeDmCvar = new("milknet_hear_min_volume_dm", "deathmatch: learned bots drop sounds whose perceived volume (type loudness x distance falloff) is below this (0 = off; spec-8 models ignore it and hear as trained)", 0.2f);
    public FakeConVar<int> DmLoadoutCvar = new("milknet_dm_loadout", "deathmatch: learned bots get a primary + secondary drawn from the pros' weapon time per map and side at each spawn", 1);
    public FakeConVar<int> PrefixModelCvar = new("milknet_prefix_model", "show the loaded model in the tag, e.g. [milknet v4] Pro (1)", 1);
    public FakeConVar<float> TickBudgetCvar = new("milknet_tick_budget_ms", "game-thread ML cost per tick that counts as over budget (64 ticks in a row degrade one bot)", 2.0f);
    public FakeConVar<string> ModelCvar = new("milknet_model", "policy files to load: v2 (feature spec v1, default) or v3 (feature spec v2, human-perception inputs; rig only)", "v2");
    public FakeConVar<string> ModelMixCvar = new("milknet_model_mix", "several models side by side, e.g. \"v8:1,v10e7:1\" = a ratio over the learned bots (empty = milknet_model alone)", "");
    private string rejectedModelMix = "";
    public FakeConVar<int> RolloutRecordCvar = new("milknet_rollout_record", "private rig only: log learned-bot transitions to rollouts/ for PPO (needs sv_lan 1)", 0);
    public FakeConVar<int> ScenarioEnableCvar = new("milknet_scenario_enable", "private rig only: allow the demo-scenario evaluation commands (needs sv_lan 1)", 0);
    private ScenarioRunner? scenario;
    private long namedDegradeEvents;
    private string namedModel = "";
    public FakeConVar<string> MixCvar = new("milknet_mix", "tier shares of the ML bots, e.g. pro:10,25k:15,20k:25,avg:50", "pro:10,25k:15,20k:25,avg:50");
    public FakeConVar<string> MixCountsCvar = new("milknet_mix_counts", "absolute ML bot counts pro,25k,20k,avg (empty = use milknet_mix)", "");
    public FakeConVar<int> MlQuotaCvar = new("milknet_ml_quota", "ML bots when milknet_mix is used (-1 = every bot)", -1);
    public FakeConVar<int> MinProCvar = new("milknet_min_pro", "at least this many pro bots once there are 6+ ML bots", 1);
    public FakeConVar<int> PrefixCvar = new("milknet_prefix", "tier name tag [milknet] Pro/[milknet] 25k/[milknet] 20k/[milknet] Avg (1) or none (0)", 1);
    public FakeConVar<int> RebalanceCvar = new("milknet_rebalance", "kick a surplus-tier bot to restore the mix (1)", 1);
    public FakeConVar<int> InferThreadsCvar = new("milknet_infer_threads", "ONNX intra-op threads", 1);
    public FakeConVar<int> InferAsyncCvar = new("milknet_infer_async", "run inference on a worker thread with a one-tick action delay (1, default since 0.3.2)", 1);
    public FakeConVar<int> TelemetrySecondsCvar = new("milknet_telemetry_seconds", "per-tier telemetry log interval (0 = off)", 60);
    public FakeConVar<int> RayStrideCvar = new("milknet_ray_stride", "trace eye/knee rays on alternate ticks (2) or every tick (1)", 2);
    public FakeConVar<int> ShareHeadLosCvar = new("milknet_los_share", "trace each eye-to-eye pair once per tick (1)", 1);
    public FakeConVar<int> DegradeCvar = new("milknet_degrade", "hand a bot back to native AI after 64 ticks over 2 ms (1; 0 only for measurements)", 1);
    public FakeConVar<float> MoveTemperatureScaleCvar = new("milknet_move_temp_scale", "P5 experiment: multiply every tier's movement temperature (1 = calibrated table; applies to bots assigned afterwards)", 1.0f);
    public FakeConVar<int> AutoDifficultyFixCvar = new("milknet_autodifficulty_fix", "hold bot_autodifficulty_threshold_high/low at 20/-20 after the gamemode cfg", 1);
    public const string SourceUrl = "https://github.com/milkbag19/milknet-plugin";
    public FakeConVar<string> WelcomeCvar = new("milknet_welcome", "chat line shown to each player 10 s after joining and every milknet_welcome_interval seconds (empty = off)",
        $"Bots tagged [milknet] are experimental learned bots. Plugin source (AGPL-3.0): {SourceUrl}");
    public FakeConVar<int> WelcomeIntervalCvar = new("milknet_welcome_interval", "repeat the welcome line to everyone every N seconds while humans are on (0 = only on join)", 600);
    public FakeConVar<int> NativePrefixCvar = new("milknet_prefix_native", "tag bots the policy is not driving as [milknet] Stock (1) or leave their stock name (0)", 0);
    public FakeConVar<int> HoldBotQuotaCvar = new("milknet_hold_bot_quota", "re-assert this bot_quota every 10 s if anything changed it (0 = off)", 0);
    public FakeConVar<int> NoHibernateCvar = new("milknet_no_hibernate", "keep sv_hibernate_when_empty at 0 (re-checked every 10 s)", 0);
    private long quotaRepairs, hibernateRepairs;
    private const string ServerConfigName = "milknet_server.cfg";
    private int assignmentHoldUntilTick;
    private long tickExceptions;
    private bool mlFaulted;
    private long welcomeLinesShown;

    private MlController? ml;
    private bool mlReloadRequested;
    private DateTime lastRebalanceUtc = DateTime.MinValue;
    private long rebalanceKicks;
    private string mixError = "";
    private int[] tierTargets = new int[4];
    private int mlTarget;
    private long autoDifficultyFixes;

    public override void Load(bool hotReload)
    {
        log = new MilkNetLog(Path.Combine(ModuleDirectory, "milknet.log"));
        log.Write($"load version={ModuleVersion} hot_reload={hotReload}");
        ml = new MlController(log, ModuleDirectory, DriverFor, ReleaseSlot, Environment.TickCount);
        try { dmLoadout = DmLoadout.Load(Path.Combine(ModuleDirectory, "data", "dm_loadouts.json")); }
        catch (Exception error) { Log($"dm_loadout load failed: {error.Message}"); }
        ml.Load(InferThreadsCvar.Value, InferAsyncCvar.Value != 0);
        InferThreadsCvar.ValueChanged += (_, _) => mlReloadRequested = true;
        InferAsyncCvar.ValueChanged += (_, _) => mlReloadRequested = true;
        PrefixModelCvar.ValueChanged += (_, _) => { if (ml != null) foreach (var bot in ml.BotsBySlot.Values) ApplyName(bot); };
        PrefixCvar.ValueChanged += (_, _) => { if (ml != null) foreach (var bot in ml.BotsBySlot.Values) ApplyName(bot); };

        RegisterListener<Listeners.OnTick>(OnTick);
        RegisterListener<Listeners.OnMapStart>(OnMapStart);
        if (hotReload)
        {
            assignmentHoldUntilTick = serverTick + 3 * 64;
            AddTimer(1.0f, ExecServerConfig, TimerFlags.STOP_ON_MAPCHANGE);
        }
        RegisterEventHandler<EventPlayerConnectFull>((gameEvent, _) =>
        {
            var joined = gameEvent.Userid;
            if (joined == null || !joined.IsValid || joined.IsBot || joined.IsHLTV) return HookResult.Continue;
            int joinedSlot = joined.Slot;
            int? joinedUserId = joined.UserId;
            AddTimer(10.0f, () =>
            {
                var player = Utilities.GetPlayerFromSlot(joinedSlot);
                if (player == null || !player.IsValid || player.UserId != joinedUserId || WelcomeCvar.Value.Trim().Length == 0) return;
                player.PrintToChat(WelcomeLine());
                welcomeLinesShown++;
            }, TimerFlags.STOP_ON_MAPCHANGE);
            return HookResult.Continue;
        });
        RegisterListener<Listeners.OnMapEnd>(OnMapEnd);
        RegisterListener<Listeners.OnClientDisconnect>(slot =>
        {
            if (driversBySlot.Remove(slot, out var driver)) driver.ReleaseAll();
            soakSlots.Remove(slot);
            soakPolicy.Forget(slot);
            ml?.Forget(slot);
        });

        RegisterEventHandler<EventWeaponFire>((gameEvent, _) =>
        {
            var shooter = gameEvent.Userid;
            if (shooter != null && shooter.IsValid && shooter.UserId is int shooterUserId) ml?.OnAnyFire(shooterUserId, gameEvent.Silenced);
            if (shooter == null || !shooter.IsValid || !shooter.IsBot) return HookResult.Continue;
            weaponFireEvents++;
            scenario?.OnFire(shooter.Slot);
            selfTest?.OnWeaponFire(shooter.Slot);
            tierStats.OnWeaponFire(shooter);
            if (ml != null)
            {
                ml.OnFire(shooter.Slot);
                var shooterPawn = shooter.PlayerPawn.Value;
                float speed = shooterPawn != null && shooterPawn.IsValid ? GameState.HorizontalSpeed(shooterPawn) : 0f;
                ml.Telemetry.OnShot(shooter.Slot, speed, Server.CurrentTime);
            }
            return HookResult.Continue;
        });
        // validation only (derived footstep / reload / jump rules vs the engine's events; never a model input)
        RegisterEventHandler<EventPlayerFootstep>((_, _) => { ml?.OnFootstepEvent(); return HookResult.Continue; });
        RegisterEventHandler<EventWeaponReload>((_, _) => { ml?.OnReloadEvent(); return HookResult.Continue; });
        RegisterEventHandler<EventPlayerJump>((gameEvent, _) =>
        {
            var jumper = gameEvent.Userid;
            ml?.OnJumpEvent();
            if (jumper == null || !jumper.IsValid || !jumper.IsBot) return HookResult.Continue;
            jumpEvents++;
            selfTest?.OnJump(jumper.Slot);
            subtickTest?.OnJump(jumper.Slot);
            return HookResult.Continue;
        });
        RegisterEventHandler<EventPlayerSpawn>((gameEvent, _) =>
        {
            var spawned = gameEvent.Userid;
            if (spawned != null && spawned.IsValid && spawned.UserId is int spawnedUserId) ml?.OnSpawnEvent(spawnedUserId);
            if (spawned == null || !spawned.IsValid || !spawned.IsBot) return HookResult.Continue;
            int spawnedSlot = spawned.Slot;
            if (forcedLoadout == null)
            {
                if (dmLoadout != null && DmLoadoutCvar.Value != 0 && IsDeathmatch()) AddTimer(0.3f, () => GiveDmLoadout(spawnedSlot), TimerFlags.STOP_ON_MAPCHANGE);
                return HookResult.Continue;
            }
            AddTimer(0.1f, () => GiveForcedLoadout(spawnedSlot), TimerFlags.STOP_ON_MAPCHANGE);
            return HookResult.Continue;
        });
        RegisterEventHandler<EventPlayerHurt>((gameEvent, _) =>
        {
            tierStats.OnHurt(gameEvent.Attacker, gameEvent.Userid, gameEvent.DmgHealth);
            var hurtVictim = gameEvent.Userid;
            var hurtAttacker = gameEvent.Attacker;
            if (scenario?.Running == true && hurtVictim != null && hurtVictim.IsValid)
                scenario.OnHurt(hurtAttacker != null && hurtAttacker.IsValid ? hurtAttacker.Slot : -1, hurtVictim.Slot, gameEvent.DmgHealth);
            if (ml != null && hurtVictim != null && hurtVictim.IsValid) ml.OnDamage(hurtVictim.Slot, gameEvent.DmgHealth);
            if (ml != null && hurtVictim != null && hurtVictim.IsValid && hurtAttacker != null && hurtAttacker.IsValid && hurtAttacker.UserId is int hurtAttackerUserId)
                ml.OnHitBy(hurtVictim.Slot, hurtAttackerUserId);
            if (ml != null && hurtAttacker != null && hurtAttacker.IsValid && hurtAttacker != hurtVictim) ml.Telemetry.OnHit(hurtAttacker.Slot, gameEvent.DmgHealth);
            if (ml?.Recorder != null && hurtVictim != null && hurtVictim.IsValid)
                ml.OnRewardHit(hurtAttacker != null && hurtAttacker.IsValid ? hurtAttacker.Slot : -1, hurtVictim.Slot, gameEvent.DmgHealth);
            return HookResult.Continue;
        });
        RegisterEventHandler<EventPlayerDeath>((gameEvent, _) =>
        {
            var victim = gameEvent.Userid;
            var attacker = gameEvent.Attacker;
            tierStats.OnDeath(attacker, victim, gameEvent.Headshot, gameEvent.Weapon);
            if (ml != null && victim != null && victim.IsValid && victim.UserId is int victimUserId)
            {
                var victimOrigin = victim.PlayerPawn.Value?.AbsOrigin;
                int attackerUserId = attacker != null && attacker.IsValid && attacker.UserId is int attackerId ? attackerId : -1;
                if (victimOrigin != null)
                    ml.OnDeathEvent(attackerUserId, victimUserId, new MilkNet.Runtime.Vector3d(victimOrigin.X, victimOrigin.Y, victimOrigin.Z), gameEvent.Headshot);
            }
            if (scenario?.Running == true && victim != null && victim.IsValid)
                scenario.OnDeath(attacker != null && attacker.IsValid ? attacker.Slot : -1, victim.Slot, gameEvent.Headshot);
            if (victim != null && soakSlots.Contains(victim.Slot)) soakControlledDeaths++;
            else if (victim != null && victim.IsBot) soakNativeDeaths++;
            if (attacker != null && attacker != victim && soakSlots.Contains(attacker.Slot)) soakControlledKills++;
            else if (attacker != null && attacker != victim && attacker.IsBot) soakNativeKills++;
            if (victim != null) soakPolicy.Forget(victim.Slot);
            if (ml != null && victim != null && victim.IsValid)
            {
                ml.Telemetry.OnDeath(victim.Slot);
                ml.OnDeath(victim.Slot);
                if (attacker != null && attacker.IsValid && attacker != victim) ml.Telemetry.OnKill(attacker.Slot, gameEvent.Headshot);
                if (attacker != null && attacker.IsValid && attacker != victim) ml.OnRewardKill(attacker.Slot);
            }
            return HookResult.Continue;
        });

        RegisterEventHandler<EventSmokegrenadeDetonate>((gameEvent, _) => { ml?.OnSmoke(gameEvent.Entityid, new MilkNet.Runtime.Vector3d(gameEvent.X, gameEvent.Y, gameEvent.Z), true); return HookResult.Continue; });
        RegisterEventHandler<EventSmokegrenadeExpired>((gameEvent, _) => { ml?.OnSmoke(gameEvent.Entityid, default, false); return HookResult.Continue; });
        RegisterEventHandler<EventInfernoStartburn>((gameEvent, _) => { ml?.OnFireVolume(gameEvent.Entityid, new MilkNet.Runtime.Vector3d(gameEvent.X, gameEvent.Y, gameEvent.Z), true); return HookResult.Continue; });
        RegisterEventHandler<EventInfernoExpire>((gameEvent, _) => { ml?.OnFireVolume(gameEvent.Entityid, default, false); return HookResult.Continue; });

        AddServerCommand("milknet_status", "MilkNet status", (caller, info) => Status());
        AddServerCommand("milknet_scenario_load", "private rig: load a demo scenario JSON (path, or a name under scenarios/)", (caller, info) =>
        {
            if (!ScenarioAllowed(out string reason)) { Log($"scn_refused {reason}"); return; }
            string argument = info.ArgCount > 1 ? info.GetArg(1) : "";
            string path = File.Exists(argument) ? argument : Path.Combine(ModuleDirectory, "scenarios", argument.EndsWith(".json") ? argument : argument + ".json");
            try { Log($"scn_load {scenario!.Load(path)}"); }
            catch (Exception error) { Log($"scn_load_failed {path}: {error.GetType().Name}: {error.Message}"); }
        });
        AddServerCommand("milknet_scenario_start", "private rig: start the loaded demo scenario", (caller, info) =>
        {
            if (!ScenarioAllowed(out string reason)) { Log($"scn_refused {reason}"); return; }
            Log($"scn_start_request {scenario!.Start()}");
        });
        AddServerCommand("milknet_scenario_stop", "private rig: stop the running demo scenario", (caller, info) => scenario?.Finish("stopped"));
        AddServerCommand("milknet_bots", "one line per bot: driver, alive, speed, position", (caller, info) => DescribeBots());
        AddServerCommand("milknet_traceprobes", "engine-vs-mesh LOS probes for the current map", (caller, info) =>
        {
            string probeMap = info.ArgCount > 1 ? info.GetArg(1) : currentMap;
            string maskName = info.ArgCount > 2 ? info.GetArg(2) : "solidbrush";
            foreach (var line in TraceProbes.Run(Path.Combine(ModuleDirectory, "data", $"trace_probes_{probeMap}.json"), currentMap, maskName)) Log(line);
        });
        AddServerCommand("milknet_ml_reload", "reload model/spec/tiers", (caller, info) => mlReloadRequested = true);
        AddServerCommand("milknet_debug_bot", "log per-tick features and actions of one ML bot: <slot> [ticks]", (caller, info) =>
        {
            var bot = ml?.Find(info.ArgCount > 1 ? int.Parse(info.GetArg(1)) : -1);
            if (bot != null) bot.DebugTicksLeft = info.ArgCount > 2 ? int.Parse(info.GetArg(2)) : 64;
        });
        AddServerCommand("milknet_costs", "ML cost breakdown since the last report", (caller, info) => { if (ml != null) Log($"ml_cost {ml.DescribeCosts()}"); });
        AddServerCommand("milknet_telemetry", "per-tier telemetry now", (caller, info) =>
        {
            if (ml == null) return;
            if (info.ArgCount > 1 && info.GetArg(1) == "reset") { ml.Telemetry.Reset(); Log("telemetry reset"); return; }
            foreach (var line in ml.Telemetry.RollWindow()) Log(line);
        });
        AddServerCommand("milknet_selftest", "scripted actuator test", (caller, info) => StartSelfTest());
        AddServerCommand("milknet_subtick_test", "sub-tick replay test on one slot", (caller, info) => StartSubtickTest(info));
        AddServerCommand("milknet_soak", "drive N bots with the stand-in policy", (caller, info) => StartSoak(info));
        AddServerCommand("milknet_soak_stop", "stop the soak", (caller, info) => StopSoak("command"));
        AddServerCommand("milknet_release", "release every bot", (caller, info) => ReleaseEverything("command"));
        AddServerCommand("milknet_keepalive", "bots-only round keeper strategy", (caller, info) =>
        {
            if (info.ArgCount > 1) keepAliveStrategy = info.GetArg(1);
            Log($"keepalive strategy={keepAliveStrategy}");
        });
        AddServerCommand("milknet_roundfix", "apply a round-keeper strategy now", (caller, info) =>
            ApplyRoundFix(info.ArgCount > 1 ? info.GetArg(1) : "firstconnected", "manual"));
        AddServerCommand("milknet_rules", "print game-rules flags", (caller, info) => Log(DescribeRules()));
        AddServerCommand("milknet_mixcfg", "exec cfg after each map start", (caller, info) =>
        {
            if (info.ArgCount > 1) mixConfigName = info.GetArg(1) == "off" ? null : info.GetArg(1);
            if (info.ArgCount > 2) mixConfigDelaySeconds = float.Parse(info.GetArg(2));
            Log($"mixcfg={mixConfigName ?? "off"} delay_s={mixConfigDelaySeconds}");
        });
        AddServerCommand("milknet_tierstats", "per-bot combat stats", (caller, info) =>
        {
            if (info.ArgCount > 1 && info.GetArg(1) == "reset") { tierStats.Reset(); Log("tierstats reset"); return; }
            foreach (var line in tierStats.Describe()) Log(line);
        });
        AddServerCommand("milknet_pin_scores", "keep bot scores at 0 so auto-difficulty never demotes them (0|1)", (caller, info) =>
        {
            if (info.ArgCount > 1) pinBotScores = info.GetArg(1) is "1" or "on";
            Log($"pin_scores={pinBotScores}");
        });
        AddServerCommand("milknet_tierdump", "log tier stats every N seconds (0 = off)", (caller, info) =>
        {
            if (info.ArgCount > 1) tierDumpSeconds = Math.Max(0, int.Parse(info.GetArg(1)));
            Log($"tierdump every_s={tierDumpSeconds}");
        });
        AddServerCommand("milknet_tierprobe", "reaction probe on/off", (caller, info) =>
        {
            if (info.ArgCount > 1) tierProbeEnabled = info.GetArg(1) is "1" or "on";
            Log($"tierprobe={tierProbeEnabled}");
        });
        AddServerCommand("milknet_profiles", "BotController profile readback", (caller, info) => DescribeProfiles());
        AddServerCommand("milknet_loadout", "force a weapon on every bot spawn (e.g. ak47) or off", (caller, info) =>
        {
            if (info.ArgCount > 1) forcedLoadout = info.GetArg(1) == "off" ? null : info.GetArg(1);
            Log($"loadout={forcedLoadout ?? "off"}");
            if (forcedLoadout != null)
                foreach (var (controller, _) in GameState.AliveBots().ToList()) GiveForcedLoadout(controller.Slot);
        });
    }

    // Clients can run plugin commands from their console; every MilkNet command is server console (or RCON) only.
    private void AddServerCommand(string name, string description, CommandInfo.CommandCallback handler) =>
        AddCommand(name, description, (caller, info) =>
        {
            if (caller != null) return;
            handler(caller, info);
        });

    public override void OnAllPluginsLoaded(bool hotReload) => ResolveControllerApi();

    // BotControllerImpl registers its capability one world update after Metamod finishes loading,
    // so the first lookup at startup can miss; OnTick retries quietly every 5 s until it resolves.
    private bool ResolveControllerApi(bool quiet = false)
    {
        if (controllerApi != null) return true;
        try
        {
            controllerApi = BotControllerCapability.Get();
        }
        catch (Exception error) when (error is KeyNotFoundException or InvalidOperationException)
        {
            if (!quiet) Log($"BotController capability lookup failed: {error.GetType().Name}: {error.Message}");
        }
        if (controllerApi == null)
        {
            if (!quiet) Log("BotController API unavailable: ML control disabled, bots stay native (fail closed)");
            return false;
        }
        Log($"BotController API resolved api_version={controllerApi.ApiVersion}");
        // Tier labels come from bot name -> botprofile.db template (ops/tier_report.py). That label is only valid
        // while auto-difficulty is held off (milknet_pin_scores 1); WatchProfileDrift logs any profile swap.
        return true;
    }

    public override void Unload(bool hotReload)
    {
        ReleaseEverything("unload");
        ml?.Recorder?.Dispose();
        ml?.Dispose();
        log?.Dispose();
    }

    private void ReleaseSlot(int slot)
    {
        if (driversBySlot.Remove(slot, out var driver)) driver.ReleaseAll();
    }

    private void Log(string message) => log?.Write(message);

    // Scenario start: a bots-only competitive round can sit in freeze/restart; clear it the way the keeper does.
    private string PrepareLiveRound()
    {
        var rules = GameRules();
        if (rules != null && (rules.FreezePeriod || rules.GameRestart || rules.WarmupPeriod))
        {
            if (rules.WarmupPeriod) Server.ExecuteCommand("mp_warmup_end");
            ApplyRoundFix("flags", "scenario_start");
        }
        return DescribeRules();
    }

    // The scenario commands take over every bot and teleport players: never on a public server.
    private bool ScenarioAllowed(out string reason)
    {
        reason = "";
        if (ScenarioEnableCvar.Value == 0) { reason = "milknet_scenario_enable is 0"; return false; }
        if (ConVar<bool>.Find("sv_lan")?.Value != true) { reason = "sv_lan is not 1"; return false; }
        if (GameState.HumanCount() > 0) { reason = "humans connected"; return false; }
        if (scenario == null && log != null) scenario = new ScenarioRunner(log, () => controllerApi, () => ml, PrepareLiveRound);
        if (scenario == null) { reason = "no log"; return false; }
        return true;
    }

    private BotDriver DriverFor(int slot)
    {
        if (!driversBySlot.TryGetValue(slot, out var driver))
        {
            driver = new BotDriver(controllerApi!, slot);
            driversBySlot[slot] = driver;
        }
        return driver;
    }

    private void OnMapStart(string mapName)
    {
        ml?.ClearVolumes();
        currentMap = mapName;
        mapStarts++;
        stuckSinceTime = -1f;
        deadSinceBySlot.Clear();
        firstSkillByBot.Clear();
        Log($"map_start map={mapName} count={mapStarts}");
        currentMapName = mapName;
        assignmentHoldUntilTick = serverTick + 3 * 64;
        AddTimer(1.0f, ExecServerConfig, TimerFlags.STOP_ON_MAPCHANGE);
        if (ml != null)
        {
            ml.MapId = MilkNet.Runtime.FeatureSpec.MapIdFor(mapName);
            ml.SetMapName(mapName);
            ml.BotsBySlot.Clear();
            ml.ResetReadback();
            ml.BudgetGraceTicks = 640;
        }
        // The gamemode cfg resets the auto-difficulty thresholds after server.cfg; re-apply ours once it has run.
        foreach (float delaySeconds in new[] { 2f, 6f, 15f })
            AddTimer(delaySeconds, () => { ApplyAutoDifficultyFix(); RefreshFreeForAll(); }, TimerFlags.STOP_ON_MAPCHANGE);
        if (mixConfigName != null)
        {
            string configName = mixConfigName;
            // Drain with bot_quota 0, wait until no bots remain, then add the mix. bot_kick is not used: the quota manager
            // refills kicked slots with default-difficulty bots, and bots added in the same frame as a kick reuse
            // the kicked slots and come up as ghost controllers that never respawn.
            AddTimer(mixConfigDelaySeconds, () =>
            {
                Log($"mixcfg bot_quota 0 before {configName} on map={currentMap}");
                Server.ExecuteCommand("bot_quota 0");
                WaitForNoBotsThenExec(configName, attemptsLeft: 8);
            }, TimerFlags.STOP_ON_MAPCHANGE);
        }
    }

    // The quota manager drains a few bots per second and stops at two placeholders (see below).
    private void WaitForNoBotsThenExec(string configName, int attemptsLeft)
    {
        AddTimer(0.5f, () =>
        {
            var botsLeft = Utilities.GetPlayers().Where(player => player.IsValid && player.IsBot && !player.IsHLTV).ToList();
            if (botsLeft.Count > 0 && attemptsLeft > 0)
            {
                WaitForNoBotsThenExec(configName, attemptsLeft - 1);
                return;
            }
            Log($"mixcfg exec {configName} on map={currentMap} bots_left_before_exec={botsLeft.Count}");
            Server.ExecuteCommand($"exec {configName}");
            // With no humans the server keeps two placeholder bots however low bot_quota goes (kicking them just
            // adds two new ones). Once the mix is in, kick the placeholders by name; bot_kick also lowers the quota.
            var placeholderNames = botsLeft.Select(player => player.PlayerName).ToList();
            if (placeholderNames.Count == 0) return;
            AddTimer(1.5f, () =>
            {
                foreach (var placeholderName in placeholderNames)
                {
                    Log($"mixcfg kicking placeholder {placeholderName}");
                    Server.ExecuteCommand($"bot_kick \"{placeholderName}\"");
                }
                AddTimer(2.0f, () => Log($"mixcfg done on map={currentMap} bots={Utilities.GetPlayers().Count(player => player.IsValid && player.IsBot)} " +
                                          $"names={string.Join(",", Utilities.GetPlayers().Where(player => player.IsValid && player.IsBot).Select(player => player.PlayerName))}"),
                    TimerFlags.STOP_ON_MAPCHANGE);
            }, TimerFlags.STOP_ON_MAPCHANGE);
        }, TimerFlags.STOP_ON_MAPCHANGE);
    }

    private void ExecServerConfig()
    {
        string configPath = Path.Combine(Server.GameDirectory, "csgo", "cfg", ServerConfigName);
        if (!File.Exists(configPath))
        {
            Log($"server config {ServerConfigName} not found, using cvar defaults");
            return;
        }
        Server.ExecuteCommand($"exec {ServerConfigName}");
        Log($"server config exec {ServerConfigName} on map={currentMap}");
    }

    private string WelcomeLine() => $" {ChatColors.Green}[milknet]{ChatColors.Default} {WelcomeCvar.Value.Trim()}";

    private void BroadcastWelcome()
    {
        if (WelcomeCvar.Value.Trim().Length == 0 || GameState.HumanCount() == 0) return;
        Server.PrintToChatAll(WelcomeLine());
        welcomeLinesShown++;
    }

    private void OnMapEnd()
    {
        Log($"map_end map={currentMap}");
        foreach (var driver in driversBySlot.Values) driver.ReleaseAll();
        driversBySlot.Clear();
        soakSlots.Clear();
    }

    private void OnTick()
    {
        serverTick++;
        long now = Stopwatch.GetTimestamp();
        if (lastTickTimestamp != 0)
        {
            double intervalMilliseconds = Stopwatch.GetElapsedTime(lastTickTimestamp, now).TotalMilliseconds;
            RecordInterval(intervalMilliseconds);
        }
        lastTickTimestamp = now;

        if (serverTick % 64 == 0 && scenario?.Running != true) KeepAlive();
        if (pinBotScores && serverTick % 16 == 0) ResetBotScores();
        if (controllerApi != null && serverTick % 320 == 0) WatchProfileDrift();

        if (controllerApi == null)
        {
            if (serverTick % 320 == 0) ResolveControllerApi(quiet: true);
            if (serverTick % 320 == 0) WriteStatusFile();
            return;
        }
        if (ml != null)
        {
            ml.StrictPerception = StrictPerceptionCvar.Value != 0;
            if (serverTick % 64 == 0) { ml.HearRadiusCap = HearRadiusCvar.Value; ml.HearMinVolume = IsDeathmatch() ? HearMinVolumeDmCvar.Value : 0.0; }
        }
        bool controlling = selfTest?.Running == true || subtickTest?.Running == true || soakBotCount > 0;
        if (ml != null)
        {
            if (ModelCvar.Value != ml.ModelName && (MlController.KnownModels.ContainsKey(ModelCvar.Value)
                || (ModelCvar.Value == "rl" && ConVar<bool>.Find("sv_lan")?.Value == true && File.Exists(Path.Combine(ModuleDirectory, "data", "policy_rl.onnx")))))
            {
                Log($"milknet_model {ml.ModelName} -> {ModelCvar.Value}: reloading");
                ml.ModelName = ModelCvar.Value;
                mlReloadRequested = true;
            }
            if (ModelMixCvar.Value != ml.ModelMix && ModelMixCvar.Value != rejectedModelMix)
            {
                var unknown = MlController.ParseModelMix(ModelMixCvar.Value, ml.ModelName).Select(entry => entry.Name).Where(name => !MlController.KnownModels.ContainsKey(name)).ToList();
                if (unknown.Count > 0)
                {
                    rejectedModelMix = ModelMixCvar.Value;
                    Log($"milknet_model_mix \"{ModelMixCvar.Value}\" ignored: unknown model {string.Join(",", unknown)}");
                }
                else
                {
                    Log($"milknet_model_mix \"{ml.ModelMix}\" -> \"{ModelMixCvar.Value}\": reloading");
                    ml.ModelMix = ModelMixCvar.Value;
                    mlReloadRequested = true;
                }
            }
            if (mlReloadRequested)
            {
                mlReloadRequested = false;
                mlFaulted = false;
                tickExceptions = 0;
                foreach (var bot in ml.BotsBySlot.Values.Where(bot => bot.IsMl)) ReleaseSlot(bot.Slot);
                ml.Load(InferThreadsCvar.Value, InferAsyncCvar.Value != 0);
                ml.BudgetGraceTicks = 640;
            }
            ml.Enabled = MlEnabledCvar.Value != 0 && !controlling && !mlFaulted;
            ml.RayStride = RayStrideCvar.Value;
            ml.DegradeOnBudget = DegradeCvar.Value != 0;
            ml.TickCostLimitMilliseconds = Math.Clamp(TickBudgetCvar.Value, 0.5, 12.0);
            bool recordWanted = RolloutRecordCvar.Value != 0 && ConVar<bool>.Find("sv_lan")?.Value == true && GameState.HumanCount() == 0 && ml.Loaded;
            if (recordWanted && (ml.Recorder == null || ml.Recorder.FeatureCount != ml.FeatureCount))
            {
                ml.Recorder?.Dispose();
                ml.Recorder = new RolloutRecorder(Path.Combine(ModuleDirectory, "rollouts"), ml.FeatureCount, ml.ModelName);
                Log($"rollout recording on: features={ml.FeatureCount} model={ml.ModelName}");
            }
            else if (!recordWanted && ml.Recorder != null)
            {
                Log($"rollout recording off: {ml.Recorder.Records} records");
                ml.Recorder.Dispose();
                ml.Recorder = null;
            }
            ml.MoveTemperatureScale = MoveTemperatureScaleCvar.Value;
            ml.ShareHeadLos = ShareHeadLosCvar.Value != 0;
            try
            {
                if (serverTick % 16 == 0) UpdateBotRegistry();
                ml.Tick(serverTick, controllerApi);
                if (ml.DegradeEvents != namedDegradeEvents || ml.ModelName + "|" + ml.ModelMix != namedModel)
                {
                    namedDegradeEvents = ml.DegradeEvents;
                    namedModel = ml.ModelName + "|" + ml.ModelMix;
                    foreach (var bot in ml.BotsBySlot.Values) ApplyName(bot);
                }
                if (scenario?.Running == true) scenario.Tick();
            }
            catch (Exception error)
            {
                // Fail closed: every learned bot goes back to native AI; three failures switch ML off until a reload.
                tickExceptions++;
                if (tickExceptions <= 5) Log($"ml tick exception #{tickExceptions}: {error}");
                try { ml.DegradeAll("tick_exception"); } catch (Exception) { ReleaseEverything("tick_exception"); }
                if (tickExceptions >= 3 && !mlFaulted)
                {
                    mlFaulted = true;
                    ml.Enabled = false;
                    ReleaseEverything("ml_faulted");
                    Log("ml faulted after 3 tick exceptions: ML control off until milknet_ml_reload, every bot is native");
                }
            }
            if (TelemetrySecondsCvar.Value > 0 && serverTick % (64 * TelemetrySecondsCvar.Value) == 0)
            {
                foreach (var line in ml.Telemetry.RollWindow()) Log(line);
                Log($"ml_cost {ml.DescribeCosts()} telemetry_cost[{ml.TelemetryCost.DescribeWindowAndReset()}] {DescribeIntervalsAndReset()} rss_mb={ResidentMemoryKilobytes() / 1024} managed_mb={GC.GetTotalMemory(false) / (1024 * 1024)} {DescribeTierCounts()}");
                ml.TracesThisWindow = 0;
            }
            if (serverTick % 320 == 0) WriteStatusFile();
            if (serverTick % 640 == 0 && AutoDifficultyFixCvar.Value != 0) CheckAutoDifficulty();
            if (serverTick % 640 == 320) HoldServerCvars();
        }
        if (controlling)
        {
            controlCost.Begin();
            if (selfTest?.Running == true) selfTest.Tick();
            else if (subtickTest?.Running == true) subtickTest.Tick();
            else SoakTick();
            controlCost.End();
        }

        if (tierProbeEnabled && serverTick % 4 == 0)
        {
            probeCost.Begin();
            soakPolicy.TracesThisWindow += tierStats.Probe(GameState.AlivePlayers());
            probeCost.End();
        }

        if (WelcomeIntervalCvar.Value > 0 && serverTick % (64 * WelcomeIntervalCvar.Value) == 0) BroadcastWelcome();
        if (soakBotCount > 0 && serverTick % (64 * soakStatusSeconds) == 0) SoakStatus();
        if (tierDumpSeconds > 0 && serverTick % (64 * tierDumpSeconds) == 0)
            foreach (var line in tierStats.Describe()) Log(line);
    }

    private readonly List<double> intervalWindow = new();
    private double worstIntervalMilliseconds;
    private long intervalsOver50Milliseconds;

    private void RecordInterval(double intervalMilliseconds)
    {
        intervalWindow.Add(intervalMilliseconds);
        if (intervalMilliseconds > worstIntervalMilliseconds) worstIntervalMilliseconds = intervalMilliseconds;
        if (intervalMilliseconds > 50) intervalsOver50Milliseconds++;
    }

    private string DescribeIntervalsAndReset()
    {
        if (intervalWindow.Count == 0) return "tick_interval n=0";
        intervalWindow.Sort();
        string description =
            $"tick_interval n={intervalWindow.Count} avg_ms={intervalWindow.Average():F2} p99_ms={intervalWindow[(int)(0.99 * (intervalWindow.Count - 1))]:F2} max_ms={intervalWindow[^1]:F2} over_50ms_total={intervalsOver50Milliseconds}";
        intervalWindow.Clear();
        return description;
    }

    private static bool IsDeathmatch() => ConVar<int>.Find("game_type")?.Value == 1 && ConVar<int>.Find("game_mode")?.Value == 2;

    // Deathmatch loadout for learned bots only (stock bots buy for themselves): knife + a primary and a secondary of
    // the bot's own team buy menu, drawn from the pros' weapon time on this map (DmLoadout).
    private void GiveDmLoadout(int slot)
    {
        if (dmLoadout == null || ml == null) return;
        var controller = Utilities.GetPlayerFromSlot(slot);
        if (controller == null || !controller.IsValid || !controller.PawnIsAlive) return;
        if (!ml.BotsBySlot.TryGetValue(slot, out var bot) || !bot.IsMl) return;
        var picked = dmLoadout.Pick(currentMapName, controller.TeamNum);
        if (picked == null) return;
        controller.RemoveWeapons();
        controller.GiveNamedItem("weapon_knife");
        controller.GiveNamedItem($"weapon_{picked.Value.Secondary}");
        controller.GiveNamedItem($"weapon_{picked.Value.Primary}");
        loadoutsGiven++;
        if (dmLoadout.Given % 25 == 0) Log($"dm_loadout map={currentMapName} n={dmLoadout.Given} given/pro {dmLoadout.Describe(currentMapName)}");
    }

    // Fixed-weapon deathmatch for tier measurements: knife + the forced primary, nothing else.
    private void GiveForcedLoadout(int slot)
    {
        if (forcedLoadout == null) return;
        var controller = Utilities.GetPlayerFromSlot(slot);
        if (controller == null || !controller.IsValid || !controller.PawnIsAlive) return;
        controller.RemoveWeapons();
        controller.GiveNamedItem("weapon_knife");
        controller.GiveNamedItem($"weapon_{forcedLoadout}");
        loadoutsGiven++;
    }

    // bot_autodifficulty_threshold_high (gamemode cfgs set 0, max 20) demotes any bot whose contribution score is
    // above the average human score; with no humans every bot that scores is stepped down to Easy within minutes.
    // Holding bot scores at 0 keeps the template the bot was added with (bots-only measurement servers only:
    // it also blanks the scoreboard).
    private void ResetBotScores()
    {
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsValid || !controller.IsBot || controller.Score == 0) continue;
            controller.Score = 0;
            Utilities.SetStateChanged(controller, "CCSPlayerController", "m_iScore");
            scoreResets++;
        }
    }

    // Logs every change of a bot's profile skill after it joined (auto-difficulty swaps the whole profile).
    private void WatchProfileDrift()
    {
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsValid || !controller.IsBot || controller.IsHLTV) continue;
            if (!controllerApi!.GetBotProfile(controller.Slot, out var profile)) continue;
            string key = $"{controller.Slot}:{controller.PlayerName}";
            if (!firstSkillByBot.TryGetValue(key, out float firstSkill))
            {
                firstSkillByBot[key] = profile.Skill;
                continue;
            }
            if (MathF.Abs(firstSkill - profile.Skill) < 0.001f) continue;
            profileDriftEvents++;
            Log($"profile_drift name={controller.PlayerName} slot={controller.Slot} joined_skill={firstSkill:F2} now_skill={profile.Skill:F2} score={controller.Score} pin_scores={pinBotScores}");
            firstSkillByBot[key] = profile.Skill;
        }
    }

    // ---- bots-only round keeper ----

    private CCSGameRules? GameRules() =>
        Utilities.FindAllEntitiesByDesignerName<CCSGameRulesProxy>("cs_gamerules").FirstOrDefault()?.GameRules;

    private string DescribeRules()
    {
        var rules = GameRules();
        if (rules == null) return "rules: none";
        return $"rules map={currentMap} first_connected={rules.FirstConnected} freeze={rules.FreezePeriod} game_restart={rules.GameRestart} " +
               $"warmup={rules.WarmupPeriod} match_started={rules.HasMatchStarted} restart_round_time={rules.RestartRoundTime:F1} " +
               $"round_start_time={rules.RoundStartTime:F1} now={Server.CurrentTime:F1} rounds_played={rules.TotalRoundsPlayed} humans={GameState.HumanCount()}";
    }

    private void ApplyRoundFix(string strategy, string reason)
    {
        var proxy = Utilities.FindAllEntitiesByDesignerName<CCSGameRulesProxy>("cs_gamerules").FirstOrDefault();
        var rules = proxy?.GameRules;
        if (proxy == null || rules == null) { Log("roundfix: no gamerules"); return; }
        Log($"roundfix strategy={strategy} reason={reason} before: {DescribeRules()}");
        switch (strategy)
        {
            case "firstconnected":
                rules.FirstConnected = true;
                Utilities.SetStateChanged(proxy, "CCSGameRulesProxy", "m_pGameRules");
                break;
            case "terminate":
                rules.TerminateRound(1.0f, RoundEndReason.RoundDraw);
                break;
            case "flags":
                // Bots-only servers never leave the initial restart (FreezePeriod + GameRestart stay set, see
                // SPIKE-REPORT P0). Clearing both and respawning the bots once lets deathmatch respawn take over.
                rules.FreezePeriod = false;
                rules.GameRestart = false;
                Utilities.SetStateChanged(proxy, "CCSGameRulesProxy", "m_pGameRules");
                AddTimer(0.5f, () =>
                {
                    int respawned = 0;
                    foreach (var controller in Utilities.GetPlayers())
                    {
                        if (!controller.IsValid || !controller.IsBot || controller.TeamNum < 2 || controller.PawnIsAlive) continue;
                        controller.Respawn();
                        respawned++;
                    }
                    Log($"roundfix flags: respawned {respawned} dead bots");
                }, TimerFlags.STOP_ON_MAPCHANGE);
                break;
            default:
                Log($"roundfix: unknown strategy {strategy}");
                return;
        }
        keepAliveInterventions++;
        AddTimer(2.0f, () => Log($"roundfix after 2s: {DescribeRules()}"), TimerFlags.STOP_ON_MAPCHANGE);
    }

    private void KeepAlive()
    {
        if (keepAliveStrategy == "off") return;
        var rules = GameRules();
        if (rules == null) return;
        bool humansPresent = GameState.HumanCount() > 0;
        bool stuck = !humansPresent && (rules.FreezePeriod || rules.GameRestart) && !rules.WarmupPeriod;
        if (!stuck) stuckSinceTime = -1f;
        else if (stuckSinceTime < 0f) stuckSinceTime = Server.CurrentTime;
        else if (Server.CurrentTime - stuckSinceTime > 3f)
        {
            ApplyRoundFix(keepAliveStrategy, "stuck_3s_no_humans");
            stuckSinceTime = -1f;
        }

        // Last resort: a bot dead for over 10 s in deathmatch means respawning stopped.
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsValid || !controller.IsBot || controller.TeamNum < 2) continue;
            if (controller.PawnIsAlive) { deadSinceBySlot.Remove(controller.Slot); continue; }
            if (!deadSinceBySlot.TryGetValue(controller.Slot, out float deadSince)) { deadSinceBySlot[controller.Slot] = Server.CurrentTime; continue; }
            if (Server.CurrentTime - deadSince <= 10f || rules.FreezePeriod) continue;
            controller.Respawn();
            botRespawnInterventions++;
            deadSinceBySlot.Remove(controller.Slot);
            Log($"keepalive: respawned slot={controller.Slot} name={controller.PlayerName} dead_for_s={Server.CurrentTime - deadSince:F0}");
        }
    }

    // ---- test runners ----

    private void StartSelfTest()
    {
        if (!ResolveControllerApi()) return;
        StopSoak("selftest");
        selfTest = new SelfTest(DriverFor, log!);
        controlCost.DescribeWindowAndReset();
        selfTest.Start();
    }

    private void StartSubtickTest(CommandInfo info)
    {
        if (!ResolveControllerApi()) return;
        int slot = info.ArgCount > 1 ? int.Parse(info.GetArg(1)) : GameState.AliveBots().Select(pair => pair.Controller.Slot).FirstOrDefault(-1);
        if (slot < 0) { Log("subtick: no bot"); return; }
        StopSoak("subtick");
        subtickTest = new SubtickTest(controllerApi!, DriverFor(slot), slot, log!);
        subtickTest.Start();
    }

    // ---- soak ----

    private void StartSoak(CommandInfo info)
    {
        if (!ResolveControllerApi()) return;
        selfTest?.Abort();
        soakBotCount = info.ArgCount > 1 ? int.Parse(info.GetArg(1)) : 4;
        if (info.ArgCount > 2) soakStatusSeconds = Math.Max(5, int.Parse(info.GetArg(2)));
        soakStartedUtc = DateTime.UtcNow;
        soakControlledKills = soakControlledDeaths = soakNativeKills = soakNativeDeaths = 0;
        controlCost.DescribeWindowAndReset();
        actuationCost.DescribeWindowAndReset();
        probeCost.DescribeWindowAndReset();
        DescribeIntervalsAndReset();
        Log($"soak start bots={soakBotCount} status_every_s={soakStatusSeconds} map={currentMap}");
    }

    private void StopSoak(string reason)
    {
        if (soakBotCount == 0) return;
        Log($"soak stop reason={reason}");
        SoakStatus();
        soakBotCount = 0;
        ReleaseEverything(reason);
    }

    private void ReleaseEverything(string reason)
    {
        selfTest?.Abort();
        subtickTest?.Abort();
        foreach (var driver in driversBySlot.Values) driver.ReleaseAll();
        driversBySlot.Clear();
        soakSlots.Clear();
        Log($"released all drivers reason={reason}");
    }

    private void SoakTick()
    {
        var alivePlayers = GameState.AlivePlayers();
        if (soakSlots.Count < soakBotCount)
        {
            foreach (var controller in Utilities.GetPlayers().Where(player => player.IsValid && player.IsBot && !player.IsHLTV && player.TeamNum >= 2)
                         .OrderBy(player => player.Slot))
            {
                if (soakSlots.Count >= soakBotCount) break;
                if (soakSlots.Add(controller.Slot)) Log($"soak: controlling slot={controller.Slot} name={controller.PlayerName}");
            }
        }
        long actuationTicks = 0;
        foreach (var (controller, pawn) in alivePlayers)
        {
            if (!soakSlots.Contains(controller.Slot)) continue;
            var driver = DriverFor(controller.Slot);
            if (!driver.AcquireNativeLock()) continue;
            var command = soakPolicy.Decide(controller, pawn, alivePlayers);
            long applyStart = Stopwatch.GetTimestamp();
            driver.Apply(command, pawn.Handle);
            actuationTicks += Stopwatch.GetTimestamp() - applyStart;
        }
        actuationCost.Record(actuationTicks * 1000.0 / Stopwatch.Frequency);
    }

    private static long ResidentMemoryKilobytes()
    {
        try
        {
            foreach (var line in File.ReadLines("/proc/self/status"))
                if (line.StartsWith("VmRSS:")) return long.Parse(line.Split(' ', StringSplitOptions.RemoveEmptyEntries)[1]);
        }
        catch (IOException) { }
        return -1;
    }

    private void SoakStatus()
    {
        long rebuilds = driversBySlot.Values.Sum(driver => driver.TokenRebuilds);
        long failures = driversBySlot.Values.Sum(driver => driver.ApplyFailures);
        int controlledAlive = GameState.AliveBots().Count(pair => soakSlots.Contains(pair.Controller.Slot));
        int botsConnected = Utilities.GetPlayers().Count(player => player.IsValid && player.IsBot);
        Log($"soak_status minutes={(DateTime.UtcNow - soakStartedUtc).TotalMinutes:F1} map={currentMap} bots={botsConnected} controlled={soakSlots.Count} controlled_alive={controlledAlive} " +
            $"control_cost[{controlCost.DescribeWindowAndReset()}] actuation_cost[{actuationCost.DescribeWindowAndReset()}] probe_cost[{probeCost.DescribeWindowAndReset()}] {DescribeIntervalsAndReset()} " +
            $"token_rebuilds={rebuilds} apply_failures={failures} kills_controlled={soakControlledKills} deaths_controlled={soakControlledDeaths} " +
            $"kills_native={soakNativeKills} deaths_native={soakNativeDeaths} weapon_fire={weaponFireEvents} jumps={jumpEvents} traces={soakPolicy.TracesThisWindow} " +
            $"keepalive_fixes={keepAliveInterventions} respawn_fixes={botRespawnInterventions} loadouts={loadoutsGiven} rss_mb={ResidentMemoryKilobytes() / 1024} managed_mb={GC.GetTotalMemory(false) / (1024 * 1024)}");
        soakPolicy.TracesThisWindow = 0;
    }

    private void Status()
    {
        double learnedMinutes = Math.Max(1e-6, (serverTick - soundsWindowStartTick) / 64.0 / 60.0) * Math.Max(1, ml?.BotsBySlot.Values.Count(bot => bot.IsMl) ?? 1);
        Log($"status model={ml?.ModelName} version={ml?.DisplayVersion} model_mix=\"{ml?.ModelMix}\" models={(ml == null ? "" : string.Join(",", ml.Models.Select(slot => $"{slot.Name}:{slot.Weight}:{ml.BotsBySlot.Values.Count(bot => bot.IsMl && bot.Brain == slot)}")))} strict={StrictPerceptionCvar.Value} hear_cap={ml?.HearRadiusCap ?? 0} hear_min_volume={ml?.HearMinVolume ?? 0:F2} sounds_heard_per_min={((ml?.SoundsHeard ?? 0) - soundsWindowStart) / learnedMinutes:F1} api={(controllerApi != null ? controllerApi.ApiVersion.ToString() : "none")} drivers={driversBySlot.Count} " +
            $"locked={driversBySlot.Values.Count(driver => driver.HasLock)} soak_bots={soakBotCount} selftest={selfTest?.Running} " +
            $"control_cost_total[{controlCost.DescribeTotals()}] weapon_fire={weaponFireEvents} jumps={jumpEvents} keepalive={keepAliveStrategy}");
        soundsWindowStart = ml?.SoundsHeard ?? 0;
        soundsWindowStartTick = serverTick;
        if (ml != null)
            Log($"status ml enabled={ml.Enabled} loaded={ml.Loaded} load_error=\"{ml.LoadError}\" signatures={(controllerApi != null ? "api_resolved" : "api_missing")} " +
                $"hooks={ml.HooksStatus} model_sha256={ml.Model?.Sha256 ?? "none"} tiers={ml.TierTableVersion} " +
                $"inference={(ml.AsyncInference ? "async" : "sync")} threads={ml.IntraOpThreads} tick_ms_p50={ml.StatusP50:F3} tick_ms_p99={ml.StatusP99:F3} " +
                $"vision_ms_per_bot_tick={ml.VisionMillisecondsPerBotTick:F4} vision_traces={ml.VisionTraces} vision_reused={ml.VisionReused} " +
                $"hearing_ms_per_bot_tick={ml.HearingMillisecondsPerBotTick:F4} hearing_traces={ml.HearingTraces} hearing_shared={ml.HearingSharedTraces} hearing_bot_ticks={ml.HearingBotTicks} " +
                $"sound_validation[{ml.DescribeSoundValidation()}] " +
                $"tick_total[{ml.TickCost.DescribeTotals()}] late_ticks={ml.LateTicks} degrade_events={ml.DegradeEvents} stall_events={ml.StallEvents} tick_exceptions={tickExceptions} faulted={mlFaulted} quota_repairs={quotaRepairs} hibernate_repairs={hibernateRepairs} welcome_lines={welcomeLinesShown} rebalance_kicks={rebalanceKicks} " +
                $"mix=\"{MixCvar.Value}\" mix_counts=\"{MixCountsCvar.Value}\" targets={string.Join(",", tierTargets)} mix_error=\"{mixError}\" {DescribeTierCounts()}");
        Log(DescribeRules());
    }

    private string DescribeTierCounts()
    {
        if (ml == null) return "bots=none";
        var counts = ml.BotsBySlot.Values.GroupBy(bot => bot.Degraded ? "degraded" : bot.TierName).ToDictionary(group => group.Key, group => group.Count());
        return "bots_per_tier=" + string.Join(",", new[] { "pro", "25k", "20k", "avg", "native", "degraded" }.Select(tier => $"{tier}:{counts.GetValueOrDefault(tier)}"));
    }

    // Machine-readable status for csite to poll (written every 5 s).
    private void WriteStatusFile()
    {
        try
        {
            var counts = new Dictionary<string, int>();
            if (ml != null)
                foreach (var bot in ml.BotsBySlot.Values)
                {
                    string key = bot.Degraded ? "degraded" : bot.TierName;
                    counts[key] = counts.GetValueOrDefault(key) + 1;
                }
            var status = new Dictionary<string, object?>
            {
                ["time_utc"] = DateTime.UtcNow.ToString("o"),
                ["plugin_version"] = ModuleVersion,
                ["map"] = currentMap,
                ["ml_enabled"] = ml?.Enabled ?? false,
                ["ml_loaded"] = ml?.Loaded ?? false,
                ["ml_load_error"] = ml?.LoadError,
                ["botcontroller_api"] = controllerApi != null ? controllerApi.ApiVersion : null,
                ["hooks_ok"] = ml?.HooksOk ?? false,
                ["hooks_status"] = ml?.HooksStatus,
                ["model_sha256"] = ml?.Model?.Sha256,
                ["tiers_version"] = ml?.TierTableVersion,
                ["inference_mode"] = ml == null ? null : (ml.AsyncInference ? "async" : "sync"),
                ["inference_threads"] = ml?.IntraOpThreads,
                ["tick_ms_p50"] = ml != null && !double.IsNaN(ml.StatusP50) ? Math.Round(ml.StatusP50, 4) : null,
                ["tick_ms_p99"] = ml != null && !double.IsNaN(ml.StatusP99) ? Math.Round(ml.StatusP99, 4) : null,
                ["vision_ms_per_bot_tick"] = ml != null && !double.IsNaN(ml.VisionMillisecondsPerBotTick) ? Math.Round(ml.VisionMillisecondsPerBotTick, 4) : null,
                ["vision_traces"] = ml?.VisionTraces ?? 0,
                ["vision_reused"] = ml?.VisionReused ?? 0,
                ["hearing_ms_per_bot_tick"] = ml != null && !double.IsNaN(ml.HearingMillisecondsPerBotTick) ? Math.Round(ml.HearingMillisecondsPerBotTick, 4) : null,
                ["hearing_traces"] = ml?.HearingTraces ?? 0,
                ["hearing_shared_traces"] = ml?.HearingSharedTraces ?? 0,
                ["sound_validation"] = ml == null ? null : new Dictionary<string, long>
                {
                    ["footstep_events"] = ml.FootstepEvents, ["derived_footstep_ticks"] = ml.DerivedFootstepTicks, ["derived_footstep_runs"] = ml.DerivedFootstepRuns,
                    ["reload_events"] = ml.ReloadEvents, ["derived_reloads"] = ml.DerivedReloads,
                    ["jump_events"] = ml.JumpEvents, ["derived_takeoffs"] = ml.DerivedTakeoffs, ["derived_hard_landings"] = ml.DerivedHardLandings,
                },
                ["bots_per_tier"] = counts,
                ["tier_targets"] = new Dictionary<string, int> { ["pro"] = tierTargets[0], ["25k"] = tierTargets[1], ["20k"] = tierTargets[2], ["avg"] = tierTargets[3] },
                ["degrade_events"] = ml?.DegradeEvents ?? 0,
                ["stall_events"] = ml?.StallEvents ?? 0,
                ["tick_exceptions"] = tickExceptions,
                ["ml_faulted"] = mlFaulted,
                ["late_ticks"] = ml?.LateTicks ?? 0,
                ["rebalance_kicks"] = rebalanceKicks,
            };
            string path = Path.Combine(ModuleDirectory, "milknet_status.json");
            string temporaryPath = path + ".tmp";
            File.WriteAllText(temporaryPath, System.Text.Json.JsonSerializer.Serialize(status));
            File.Move(temporaryPath, path, overwrite: true);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            if (serverTick % 6400 == 0) Log($"status file write failed: {error.Message}");
        }
    }

    // ---- tier assignment (PLAN §4) ----
    private void UpdateBotRegistry()
    {
        if (ml == null) return;
        var liveSlots = new HashSet<int>();
        var newBots = new List<ManagedBot>();
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsValid || !controller.IsBot || controller.IsHLTV || controller.UserId is not int userId) continue;
            liveSlots.Add(controller.Slot);
            var existing = ml.Find(controller.Slot);
            if (existing != null && existing.UserId == userId) continue;
            if (existing != null) ReleaseSlot(controller.Slot);
            var bot = ml.Register(controller.Slot, userId, controller.PlayerName);
            newBots.Add(bot);
        }
        foreach (int slot in ml.BotsBySlot.Keys.Where(slot => !liveSlots.Contains(slot)).ToList())
        {
            ReleaseSlot(slot);
            ml.Forget(slot);
        }
        if (!ml.Loaded) return;
        if (serverTick < assignmentHoldUntilTick)
        {
            foreach (var bot in ml.BotsBySlot.Values) ApplyName(bot);
            return;
        }

        int botCount = ml.BotsBySlot.Count;
        if (MixCountsCvar.Value.Trim().Length > 0)
        {
            if (TierMix.TryParseCounts(MixCountsCvar.Value, out var counts)) { tierTargets = counts; mixError = ""; }
            else mixError = $"bad milknet_mix_counts '{MixCountsCvar.Value}'";
            mlTarget = Math.Min(tierTargets.Sum(), botCount);
        }
        else
        {
            mlTarget = MlQuotaCvar.Value < 0 ? botCount : Math.Min(MlQuotaCvar.Value, botCount);
            if (TierMix.TryParsePercentages(MixCvar.Value, out var shares, out string error)) { tierTargets = TierMix.Apportion(shares, mlTarget, MinProCvar.Value); mixError = ""; }
            else mixError = error;
        }

        var current = new int[TierMix.TierOrder.Length];
        foreach (var bot in ml.BotsBySlot.Values.Where(bot => bot.IsMl)) current[bot.TierIndex]++;
        // New bots first, then natives that can be promoted, take the tier with the largest deficit.
        var candidates = newBots.Concat(ml.BotsBySlot.Values.Where(bot => !bot.IsMl && !bot.Degraded && !newBots.Contains(bot)).OrderBy(bot => bot.Slot)).ToList();
        foreach (var bot in candidates)
        {
            if (current.Sum() >= mlTarget) break;
            int tierIndex = TierMix.LargestDeficit(tierTargets, current);
            if (tierIndex < 0) break;
            ml.MakeMl(bot, tierIndex);
            current[tierIndex]++;
            Log($"tier assign slot={bot.Slot} userid={bot.UserId} name={bot.BaseName} tier={bot.TierName} targets={string.Join(",", tierTargets)} now={string.Join(",", current)}");
        }
        foreach (var bot in ml.BotsBySlot.Values) ApplyName(bot);
        if (RebalanceCvar.Value != 0) Rebalance(current);
    }

    // Kick one bot of a surplus tier while another tier is short (or there are more ML bots than wanted); the
    // replacement bot then takes the missing tier. One kick per 5 s.
    private void Rebalance(int[] current)
    {
        if (ml == null || (DateTime.UtcNow - lastRebalanceUtc).TotalSeconds < 5) return;
        bool deficit = Enumerable.Range(0, current.Length).Any(index => current[index] < tierTargets[index]);
        int surplusTier = Enumerable.Range(0, current.Length).Where(index => current[index] > tierTargets[index])
            .OrderByDescending(index => current[index] - tierTargets[index]).ThenByDescending(index => index).DefaultIfEmpty(-1).First();
        bool tooMany = current.Sum() > mlTarget;
        if (surplusTier < 0 || (!deficit && !tooMany)) return;
        var victim = ml.BotsBySlot.Values.Where(bot => bot.TierIndex == surplusTier).OrderBy(bot => bot.WasAlive).ThenByDescending(bot => bot.Slot).FirstOrDefault();
        if (victim == null) return;
        lastRebalanceUtc = DateTime.UtcNow;
        rebalanceKicks++;
        int botsBefore = ml.BotsBySlot.Count;
        Log($"rebalance kick slot={victim.Slot} userid={victim.UserId} name={victim.BaseName} tier={victim.TierName} current={string.Join(",", current)} targets={string.Join(",", tierTargets)} too_many={tooMany}");
        ReleaseSlot(victim.Slot);
        Server.ExecuteCommand($"kickid {victim.UserId}");
        if (tooMany) return;
        // bot_kick/kickid lower the bot count; if the quota manager does not refill the slot, add a bot (it gets the missing tier).
        AddTimer(2.0f, () =>
        {
            int botsNow = Utilities.GetPlayers().Count(player => player.IsValid && player.IsBot && !player.IsHLTV);
            if (botsNow < botsBefore)
            {
                Log($"rebalance bot_add bots_now={botsNow} before={botsBefore}");
                Server.ExecuteCommand("bot_add");
            }
        }, TimerFlags.STOP_ON_MAPCHANGE);
    }

    private void ApplyName(ManagedBot bot)
    {
        var controller = Utilities.GetPlayerFromSlot(bot.Slot);
        if (controller == null || !controller.IsValid || controller.UserId != bot.UserId) return;
        // Only bots the learned policy is driving carry the tag; degraded or native bots show their stock name.
        bool learned = bot.IsMl && !bot.Degraded && ml != null && ml.Driving;
        string modelName = bot.Brain?.DisplayVersion ?? ml?.DisplayVersion ?? "v2";
        bool includeModel = PrefixModelCvar.Value != 0;
        string wanted = PrefixCvar.Value == 0 ? bot.BaseName
            : learned ? TierMix.FormatName(bot.BaseName, bot.TierName, modelName, false, includeModel)
            : bot.IsMl && bot.Degraded ? TierMix.FormatName(bot.BaseName, bot.TierName, modelName, true, includeModel)
            : NativePrefixCvar.Value != 0 ? TierMix.FormatName(bot.BaseName, null, modelName, false, includeModel)
            : bot.BaseName;
        if (controller.PlayerName == wanted) return;
        controller.PlayerName = wanted;
        Utilities.SetStateChanged(controller, "CBasePlayerController", "m_iszPlayerName");
    }

    private void RefreshFreeForAll()
    {
        if (ml == null) return;
        bool freeForAll = ConVar<bool>.Find("mp_teammates_are_enemies")?.Value ?? true;
        if (freeForAll != ml.FreeForAll) Log($"ml free_for_all={freeForAll}");
        if (ml.Loaded) ml.SetFreeForAll(freeForAll);
        else ml.FreeForAll = freeForAll;
    }

    // gamemode_deathmatch.cfg sets bot_autodifficulty_threshold_high 0, which demotes stock bots whenever they outscore the
    // humans (SPIKE-REPORT P0); 20/-20 is the engine maximum and must be set after the gamemode cfg ran.
    private void ApplyAutoDifficultyFix()
    {
        if (AutoDifficultyFixCvar.Value == 0) return;
        Server.ExecuteCommand("bot_autodifficulty_threshold_high 20; bot_autodifficulty_threshold_low -20");
        autoDifficultyFixes++;
        AddTimer(0.5f, () =>
        {
            var high = ConVar<float>.Find("bot_autodifficulty_threshold_high")?.Value;
            var low = ConVar<float>.Find("bot_autodifficulty_threshold_low")?.Value;
            if (autoDifficultyFixes <= 6) Log($"autodifficulty thresholds high={high} low={low} map={currentMap}");
        }, TimerFlags.STOP_ON_MAPCHANGE);
    }

    // bot_quota drifted to 2-4 on the live server (bots kicked when it empties count against the quota) and
    // sv_hibernate_when_empty came back on after server.cfg set it off; hold both at the configured values.
    private void HoldServerCvars()
    {
        int wantedQuota = HoldBotQuotaCvar.Value;
        if (wantedQuota > 0)
        {
            var quota = ConVar<int>.Find("bot_quota")?.Value;
            if (quota != null && quota.Value != wantedQuota)
            {
                quotaRepairs++;
                Log($"bot_quota was {quota.Value}, restoring {wantedQuota} (repair #{quotaRepairs}) map={currentMap} humans={GameState.HumanCount()}");
                Server.ExecuteCommand($"bot_quota {wantedQuota}");
            }
        }
        if (NoHibernateCvar.Value != 0)
        {
            var hibernate = ConVar<bool>.Find("sv_hibernate_when_empty")?.Value;
            if (hibernate == true)
            {
                hibernateRepairs++;
                Log($"sv_hibernate_when_empty was 1, setting 0 (repair #{hibernateRepairs}) map={currentMap}");
                Server.ExecuteCommand("sv_hibernate_when_empty 0");
            }
        }
    }

    // One line per bot: who drives it, alive, speed and position (to check that every bot moves).
    private void DescribeBots()
    {
        foreach (var controller in Utilities.GetPlayers().Where(player => player.IsValid && player.IsBot && !player.IsHLTV).OrderBy(player => player.Slot))
        {
            var bot = ml?.Find(controller.Slot);
            string driver = bot == null ? "unregistered" : bot.Degraded ? "degraded" : bot.IsMl && ml!.Driving ? bot.TierName : "native";
            var pawn = controller.PlayerPawn.Value;
            bool alive = controller.PawnIsAlive && pawn != null && pawn.IsValid;
            string where = alive && pawn!.AbsOrigin != null ? $"{pawn.AbsOrigin.X:F0},{pawn.AbsOrigin.Y:F0},{pawn.AbsOrigin.Z:F0}" : "-";
            Log($"bot slot={controller.Slot} name=\"{controller.PlayerName}\" driver={driver} alive={alive} speed={(alive ? GameState.HorizontalSpeed(pawn!) : 0):F0} pos={where} kills={controller.ActionTrackingServices?.MatchStats.Kills ?? 0} deaths={controller.ActionTrackingServices?.MatchStats.Deaths ?? 0}");
        }
    }

    private void CheckAutoDifficulty()
    {
        var high = ConVar<float>.Find("bot_autodifficulty_threshold_high")?.Value;
        if (high != null && high.Value < 19.5f)
        {
            Log($"autodifficulty threshold_high reset to {high} by something; re-applying 20/-20");
            ApplyAutoDifficultyFix();
        }
    }

    private void DescribeProfiles()
    {
        if (!ResolveControllerApi()) return;
        foreach (var controller in Utilities.GetPlayers().Where(player => player.IsValid && player.IsBot).OrderBy(player => player.Slot))
        {
            if (!controllerApi!.GetBotProfile(controller.Slot, out var profile)) { Log($"profile slot={controller.Slot} unavailable"); continue; }
            controllerApi.GetBotProfileName(controller.Slot, out var profileName);
            Log($"profile slot={controller.Slot} name={controller.PlayerName} profile={profileName} skill={profile.Skill:F2} difficulty_mask={profile.Difficulty} " +
                $"reaction_s={profile.ReactionTime:F2} attack_delay_s={profile.AttackDelay:F2} aggression={profile.Aggression:F2}");
        }
    }
}
