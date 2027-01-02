using System.Text.Json;
using BotControllerApi;
using MilkNet.Runtime;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Modules.Utils;

namespace MilkNet;

// Demo-scenario evaluation (P5, private rig only; milknet_scenario_enable 1 and sv_lan 1 required).
// A scenario (pipeline/make_scenarios.py) is a window of a held-out pro demo. Every seat but the learned one is
// replayed on a bot through BotController (recorded origin, velocity, view, held buttons, weapon), and the one ML
// bot (pro tier) plays the recorded pro's seat from the same start state. Per-tick learned-bot state and the
// scenario's damage/kill/death events go to milknet.log as scn_* lines for ops/scenario_report.py.
public sealed class ScenarioRunner
{
    private sealed class SeatTrack
    {
        public float[] X = Array.Empty<float>(), Y = Array.Empty<float>(), Z = Array.Empty<float>();
        public float[] Vx = Array.Empty<float>(), Vy = Array.Empty<float>(), Vz = Array.Empty<float>();
        public float[] Pitch = Array.Empty<float>(), Yaw = Array.Empty<float>(), Duck = Array.Empty<float>();
        public int[] Flags = Array.Empty<int>(), MoveType = Array.Empty<int>(), Weapon = Array.Empty<int>();
        public long[] Buttons = Array.Empty<long>();
    }

    private sealed class Seat
    {
        public string Name = "";
        public int Team, Health, Armor, DeathIndex, KillerSeat;
        public bool Helmet;
        public string[] Weapons = Array.Empty<string>();
        public SeatTrack Track = new();
        public int Slot = -1;
        public long LockToken;
        public bool Finished;
    }

    private enum Phase { Idle, Teams, Spawn, Equip, Running }

    private readonly MilkNetLog log;
    private readonly Func<IBotControllerApi?> controllerApi;
    private readonly Func<MlController?> mlController;
    private readonly Func<string> prepareLiveRound;
    private readonly List<Seat> seats = new();
    private Phase phase = Phase.Idle;
    private int phaseTicks, scenarioTick, scenarioTicks, learnedDeadTicks;
    private string scenarioId = "";
    private int learnedShots, learnedKills, learnedDamageDealt, learnedDamageTaken;

    public bool Running => phase != Phase.Idle;
    public bool Loaded => seats.Count > 0;
    public string ScenarioId => scenarioId;

    public ScenarioRunner(MilkNetLog log, Func<IBotControllerApi?> controllerApi, Func<MlController?> mlController, Func<string> prepareLiveRound)
    {
        this.prepareLiveRound = prepareLiveRound;
        this.log = log;
        this.controllerApi = controllerApi;
        this.mlController = mlController;
    }

    public string Load(string path)
    {
        if (Running) return "scenario running";
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        var root = document.RootElement;
        seats.Clear();
        scenarioId = root.GetProperty("id").GetString() ?? "?";
        scenarioTicks = root.GetProperty("ticks").GetInt32();
        foreach (var seatElement in root.GetProperty("seats").EnumerateArray())
        {
            var track = seatElement.GetProperty("track");
            float[] Floats(string name) => track.GetProperty(name).EnumerateArray().Select(value => (float)value.GetDouble()).ToArray();
            int[] Ints(string name) => track.GetProperty(name).EnumerateArray().Select(value => value.GetInt32()).ToArray();
            seats.Add(new Seat
            {
                Name = seatElement.GetProperty("name").GetString() ?? "",
                Team = seatElement.GetProperty("team").GetInt32(),
                Health = seatElement.GetProperty("health").GetInt32(),
                Armor = seatElement.GetProperty("armor").GetInt32(),
                Helmet = seatElement.GetProperty("helmet").GetBoolean(),
                DeathIndex = seatElement.GetProperty("death_index").GetInt32(),
                KillerSeat = seatElement.GetProperty("killer_seat").GetInt32(),
                Weapons = seatElement.GetProperty("weapons").EnumerateArray().Select(value => value.GetString() ?? "").ToArray(),
                Track = new SeatTrack
                {
                    X = Floats("x"), Y = Floats("y"), Z = Floats("z"), Vx = Floats("vx"), Vy = Floats("vy"), Vz = Floats("vz"),
                    Pitch = Floats("pitch"), Yaw = Floats("yaw"), Duck = Floats("duck"), Flags = Ints("flags"),
                    MoveType = Ints("move_type"), Weapon = Ints("weapon"),
                    Buttons = track.GetProperty("buttons").EnumerateArray().Select(value => value.GetInt64()).ToArray(),
                },
            });
        }
        return $"loaded {scenarioId} map={root.GetProperty("map").GetString()} seats={seats.Count} ticks={scenarioTicks}";
    }

    public string Start()
    {
        if (!Loaded) return "no scenario loaded";
        if (Running) return "already running";
        var ml = mlController();
        if (ml == null || controllerApi() == null) return "ml controller or BotController unavailable";
        var learned = ml.BotsBySlot.Values.Where(bot => bot.IsMl && !bot.Degraded).OrderBy(bot => bot.Slot).FirstOrDefault();
        if (learned == null) return "no ML bot (set milknet_mix_counts 1,0,0,0)";
        var others = ml.BotsBySlot.Values.Where(bot => bot != learned).OrderBy(bot => bot.Slot).Select(bot => bot.Slot).ToList();
        if (others.Count < seats.Count - 1) return $"need {seats.Count} bots, have {others.Count + 1}";
        seats[0].Slot = learned.Slot;
        for (int seatIndex = 1; seatIndex < seats.Count; seatIndex++) seats[seatIndex].Slot = others[seatIndex - 1];
        foreach (var extraSlot in others.Skip(seats.Count - 1))
        {
            var extra = Utilities.GetPlayerFromSlot(extraSlot);
            var extraPawn = extra?.PlayerPawn.Value;
            if (extraPawn != null && extraPawn.IsValid && extraPawn.Health > 0) extraPawn.CommitSuicide(false, true);
        }
        log.Write($"scn_rules {prepareLiveRound()}");
        learnedShots = learnedKills = learnedDamageDealt = learnedDamageTaken = 0;
        learnedDeadTicks = 0;
        foreach (var seat in seats)
        {
            seat.Finished = false;
            var player = Utilities.GetPlayerFromSlot(seat.Slot);
            if (player != null && player.IsValid && player.TeamNum != seat.Team) player.SwitchTeam((CsTeam)seat.Team);
        }
        Enter(Phase.Teams);
        log.Write($"scn_start id={scenarioId} learned_slot={learned.Slot} seats={seats.Count} ticks={scenarioTicks}");
        return "starting";
    }

    private void Enter(Phase next)
    {
        phase = next;
        phaseTicks = 0;
    }

    public void Tick()
    {
        if (phase == Phase.Idle) return;
        phaseTicks++;
        switch (phase)
        {
            case Phase.Teams when phaseTicks >= 4:
                foreach (var seat in seats)
                {
                    var player = Utilities.GetPlayerFromSlot(seat.Slot);
                    if (player != null && player.IsValid) player.Respawn();
                }
                Enter(Phase.Spawn);
                break;
            case Phase.Spawn when phaseTicks >= 8:
                foreach (var seat in seats) Equip(seat);
                Enter(Phase.Equip);
                break;
            case Phase.Equip when phaseTicks >= 6:
                BeginReplay();
                Enter(Phase.Running);
                scenarioTick = 0;
                break;
            case Phase.Running:
                RunTick();
                break;
        }
    }

    private void Equip(Seat seat)
    {
        var player = Utilities.GetPlayerFromSlot(seat.Slot);
        var pawn = player?.PlayerPawn.Value;
        if (player == null || pawn == null || !pawn.IsValid) return;
        player.RemoveWeapons();
        player.GiveNamedItem(seat.Team == 2 ? "weapon_knife_t" : "weapon_knife");
        foreach (var weapon in seat.Weapons) player.GiveNamedItem(weapon);
        pawn.Health = Math.Max(1, seat.Health);
        Utilities.SetStateChanged(pawn, "CBaseEntity", "m_iHealth");
        pawn.ArmorValue = seat.Armor;
        Utilities.SetStateChanged(pawn, "CCSPlayerPawn", "m_ArmorValue");
        if (pawn.ItemServices != null) new CCSPlayer_ItemServices(pawn.ItemServices.Handle).HasHelmet = seat.Helmet;
        Place(seat, pawn, 0);
    }

    private static void Place(Seat seat, CCSPlayerPawn pawn, int index)
    {
        var track = seat.Track;
        pawn.Teleport(new Vector(track.X[index], track.Y[index], track.Z[index]), new QAngle(track.Pitch[index], track.Yaw[index], 0),
            new Vector(0, 0, 0));
    }

    private void BeginReplay()
    {
        var api = controllerApi()!;
        var ml = mlController()!;
        for (int seatIndex = 0; seatIndex < seats.Count; seatIndex++)
        {
            var seat = seats[seatIndex];
            var player = Utilities.GetPlayerFromSlot(seat.Slot);
            var pawn = player?.PlayerPawn.Value;
            if (pawn == null || !pawn.IsValid) continue;
            int firstWeapon = seat.Track.Weapon.Length > 0 ? seat.Track.Weapon[0] : -1;
            if (seatIndex == 0)
            {
                Place(seat, pawn, 0);
                if (firstWeapon > 0) api.SwitchBotWeapon(seat.Slot, firstWeapon);
                if (ml.BotsBySlot.TryGetValue(seat.Slot, out var learnedBot))
                {
                    learnedBot.PendingReset = true;
                    learnedBot.ViewOverrideYaw = seat.Track.Yaw[0];
                    learnedBot.ViewOverridePitch = seat.Track.Pitch[0];
                }
                continue;
            }
            seat.LockToken = api.AcquireLock(seat.Slot, LockKind.All);
            if (firstWeapon > 0) api.SwitchBotWeapon(seat.Slot, firstWeapon);
            bool registered = api.SetReplayPawn(seat.Slot, pawn.Handle);
            bool loaded = registered && api.LoadReplay(seat.Slot, BuildClip(seat));
            bool started = loaded && api.StartReplay(seat.Slot, false);
            if (!started) log.Write($"scn_replay_failed id={scenarioId} seat={seatIndex} slot={seat.Slot} registered={registered} loaded={loaded}");
        }
    }

    private static RecordingClip BuildClip(Seat seat)
    {
        var track = seat.Track;
        int length = seat.DeathIndex >= 0 ? Math.Max(1, seat.DeathIndex) : track.X.Length;
        var ticks = new ReplayTick[length];
        for (int index = 0; index < length; index++)
        {
            int previous = Math.Max(0, index - 1);
            ticks[index] = new ReplayTick
            {
                Pre = Snapshot(track, previous, index),
                Post = Snapshot(track, index, index),
                WeaponDefIndex = track.Weapon[index] > 0 ? track.Weapon[index] : -1,
                EventWeaponDefIndex = -1,
                EventDropReleaseQuatW = 1,
            };
        }
        return new RecordingClip(ticks, Array.Empty<SubtickMove>(), Array.Empty<ReplayCommandFrame>(), Array.Empty<byte>());
    }

    // Movement state of tick `stateIndex` with the view and held buttons of the command at `commandIndex`.
    private static MovementSnapshot Snapshot(SeatTrack track, int stateIndex, int commandIndex)
    {
        int flags = track.Flags[stateIndex];
        float duck = Math.Clamp(track.Duck[stateIndex], 0f, 1f);
        ulong buttons = (ulong)track.Buttons[commandIndex];
        return new MovementSnapshot
        {
            OriginX = track.X[stateIndex], OriginY = track.Y[stateIndex], OriginZ = track.Z[stateIndex],
            VelX = track.Vx[stateIndex], VelY = track.Vy[stateIndex], VelZ = track.Vz[stateIndex],
            Pitch = track.Pitch[commandIndex], Yaw = track.Yaw[commandIndex], Roll = 0,
            EntityFlags = (uint)(flags & 3),
            MoveType = (byte)Math.Clamp(track.MoveType[stateIndex], 0, 11),
            ActualMoveType = (byte)Math.Clamp(track.MoveType[stateIndex], 0, 11),
            Buttons = buttons,
            DuckAmount = duck,
            DuckSpeed = 8f,
            Ducked = (byte)(duck >= 0.5f ? 1 : 0),
            Ducking = 0,
            DesiresDuck = (byte)((buttons & 4UL) != 0 ? 1 : 0),
        };
    }

    private void RunTick()
    {
        var learnedSeat = seats[0];
        var learnedPlayer = Utilities.GetPlayerFromSlot(learnedSeat.Slot);
        var learnedPawn = learnedPlayer?.PlayerPawn.Value;
        bool learnedAlive = learnedPawn != null && learnedPawn.IsValid && learnedPawn.Health > 0 && learnedPawn.LifeState == (byte)LifeState_t.LIFE_ALIVE;
        var ml = mlController();
        ManagedBot? learnedBot = null;
        ml?.BotsBySlot.TryGetValue(learnedSeat.Slot, out learnedBot);
        if (learnedAlive)
        {
            var origin = learnedPawn!.AbsOrigin!;
            var eye = learnedPawn.EyeAngles;
            string driver = learnedBot == null ? "none" : learnedBot.Degraded ? "degraded" : learnedBot.IsMl ? learnedBot.TierName : "native";
            log.Write($"scn_tick i={scenarioTick} x={origin.X:F1} y={origin.Y:F1} z={origin.Z:F1} pitch={eye.X:F2} yaw={eye.Y:F2} " +
                      $"hp={learnedPawn.Health} inview={(learnedBot?.EnemyInView == true ? 1 : 0)} " +
                      $"err={(learnedBot?.EnemyInView == true ? Math.Sqrt(learnedBot.InViewBearing * learnedBot.InViewBearing + learnedBot.InViewElevation * learnedBot.InViewElevation) : double.NaN):F2} " +
                      $"intent={(learnedBot?.Tier?.Intent ?? 0):F0} driver={driver}");
        }
        else learnedDeadTicks++;

        for (int seatIndex = 1; seatIndex < seats.Count; seatIndex++)
        {
            var seat = seats[seatIndex];
            if (seat.Finished || seat.DeathIndex < 0 || scenarioTick < seat.DeathIndex) continue;
            seat.Finished = true;
            if (seat.KillerSeat == 0) continue; // the pro killed this player in the demo: only the learned bot may kill it here
            var pawn = Utilities.GetPlayerFromSlot(seat.Slot)?.PlayerPawn.Value;
            if (pawn != null && pawn.IsValid && pawn.Health > 0)
            {
                controllerApi()?.StopReplay(seat.Slot);
                pawn.CommitSuicide(false, true);
            }
        }

        scenarioTick++;
        if (scenarioTick >= scenarioTicks || learnedDeadTicks >= 64) Finish(learnedAlive ? "time" : "learned_dead");
    }

    public void OnFire(int slot)
    {
        if (phase != Phase.Running || slot != seats[0].Slot) return;
        learnedShots++;
        log.Write($"scn_fire i={scenarioTick}");
    }

    public void OnHurt(int attackerSlot, int victimSlot, int damage)
    {
        if (phase != Phase.Running) return;
        int attackerSeat = SeatOf(attackerSlot), victimSeat = SeatOf(victimSlot);
        if (attackerSeat == 0 && victimSeat > 0) learnedDamageDealt += damage;
        if (victimSeat == 0) learnedDamageTaken += damage;
        log.Write($"scn_hurt i={scenarioTick} attacker_seat={attackerSeat} victim_seat={victimSeat} dmg={damage}");
    }

    public void OnDeath(int attackerSlot, int victimSlot, bool headshot)
    {
        if (phase != Phase.Running) return;
        int attackerSeat = SeatOf(attackerSlot), victimSeat = SeatOf(victimSlot);
        if (attackerSeat == 0 && victimSeat > 0) learnedKills++;
        log.Write($"scn_death i={scenarioTick} attacker_seat={attackerSeat} victim_seat={victimSeat} headshot={(headshot ? 1 : 0)}");
    }

    private int SeatOf(int slot)
    {
        for (int seatIndex = 0; seatIndex < seats.Count; seatIndex++) if (seats[seatIndex].Slot == slot) return seatIndex;
        return -1;
    }

    public void Finish(string reason)
    {
        if (phase == Phase.Idle) return;
        var api = controllerApi();
        foreach (var seat in seats.Skip(1))
        {
            if (api == null) break;
            if (api.IsReplaying(seat.Slot)) api.StopReplay(seat.Slot);
            if (seat.LockToken > 0) api.ReleaseLock(seat.Slot, seat.LockToken);
            seat.LockToken = 0;
        }
        var learnedPawn = Utilities.GetPlayerFromSlot(seats[0].Slot)?.PlayerPawn.Value;
        bool alive = learnedPawn != null && learnedPawn.IsValid && learnedPawn.Health > 0;
        log.Write($"scn_end id={scenarioId} reason={reason} ticks_run={scenarioTick} alive={(alive ? 1 : 0)} hp={(alive ? learnedPawn!.Health : 0)} " +
                  $"shots={learnedShots} kills={learnedKills} dmg_dealt={learnedDamageDealt} dmg_taken={learnedDamageTaken}");
        phase = Phase.Idle;
    }
}
