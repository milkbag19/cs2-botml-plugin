using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;

namespace MilkNet;

// Per-bot combat statistics for comparing stock difficulty tiers:
// kills, deaths, headshot %, shots, hits, damage, and a reaction-time probe
// (first moment an enemy is in line of sight and inside the bot's view cone -> that bot's next shot).
public sealed class TierStats
{
    // View frustum from docs/FEATURE-SPEC.md (fov 90 at 16:9).
    private const float ViewBearingDegrees = 53.13f;
    private const float ViewElevationDegrees = 36.87f;
    private const float MaximumReactionSeconds = 2.0f;
    private const float MaximumProbeDistance = 3500f;

    public sealed class BotRecord
    {
        public string Name = "";
        public int Kills, Deaths, Headshots, Shots, Hits, Damage;
        public readonly Dictionary<string, int> KillsByWeapon = new();
        public readonly List<float> ReactionSeconds = new();
    }

    private sealed class ProbeState
    {
        public bool EnemyInView;
        public float InViewSince;
        public bool AwaitingShot;
    }

    private readonly Dictionary<string, BotRecord> recordsByName = new();
    private readonly Dictionary<int, ProbeState> probesBySlot = new();
    public DateTime StartedUtc { get; private set; } = DateTime.UtcNow;

    public void Reset()
    {
        recordsByName.Clear();
        probesBySlot.Clear();
        StartedUtc = DateTime.UtcNow;
    }

    private BotRecord RecordFor(CCSPlayerController controller)
    {
        if (!recordsByName.TryGetValue(controller.PlayerName, out var record))
        {
            record = new BotRecord { Name = controller.PlayerName };
            recordsByName[controller.PlayerName] = record;
        }
        return record;
    }

    public void OnWeaponFire(CCSPlayerController shooter)
    {
        var record = RecordFor(shooter);
        record.Shots++;
        if (probesBySlot.TryGetValue(shooter.Slot, out var probe) && probe.AwaitingShot)
        {
            float reaction = Server.CurrentTime - probe.InViewSince;
            if (reaction >= 0f && reaction <= MaximumReactionSeconds) record.ReactionSeconds.Add(reaction);
            probe.AwaitingShot = false;
        }
    }

    public void OnHurt(CCSPlayerController? attacker, CCSPlayerController? victim, int damage)
    {
        if (attacker == null || !attacker.IsValid || !attacker.IsBot || attacker == victim) return;
        var record = RecordFor(attacker);
        record.Hits++;
        record.Damage += damage;
    }

    public void OnDeath(CCSPlayerController? attacker, CCSPlayerController? victim, bool headshot, string weapon)
    {
        if (victim != null && victim.IsValid && victim.IsBot) RecordFor(victim).Deaths++;
        if (victim != null && probesBySlot.TryGetValue(victim.Slot, out var victimProbe))
        {
            victimProbe.EnemyInView = false;
            victimProbe.AwaitingShot = false;
        }
        if (attacker == null || !attacker.IsValid || !attacker.IsBot || attacker == victim) return;
        var record = RecordFor(attacker);
        record.Kills++;
        if (headshot) record.Headshots++;
        record.KillsByWeapon[weapon] = record.KillsByWeapon.GetValueOrDefault(weapon) + 1;
    }

    // Call every few ticks. Cost is one cheap cone test per pair plus a trace only for pairs in the cone.
    public long Probe(List<(CCSPlayerController Controller, CCSPlayerPawn Pawn)> alivePlayers)
    {
        long traces = 0;
        foreach (var (controller, pawn) in alivePlayers)
        {
            if (!controller.IsBot) continue;
            if (!probesBySlot.TryGetValue(controller.Slot, out var probe))
            {
                probe = new ProbeState();
                probesBySlot[controller.Slot] = probe;
            }
            var eye = GameState.EyePosition(pawn);
            float eyeYaw = pawn.EyeAngles.Y, eyePitch = pawn.EyeAngles.X;
            bool enemyInView = false;
            foreach (var (otherController, otherPawn) in alivePlayers)
            {
                if (otherController.Slot == controller.Slot) continue;
                var chest = GameState.ChestPosition(otherPawn);
                if ((chest - eye).Length() > MaximumProbeDistance) continue;
                var (pitchTowards, yawTowards) = GameState.AnglesTowards(eye, GameState.EyePosition(otherPawn));
                if (MathF.Abs(GameState.AngleDifference(eyeYaw, yawTowards)) > ViewBearingDegrees ||
                    MathF.Abs(pitchTowards - eyePitch) > ViewElevationDegrees) continue;
                traces++;
                if (GameState.TraceFraction(eye, chest, pawn) < 0.99f) continue;
                enemyInView = true;
                break;
            }
            if (enemyInView && !probe.EnemyInView)
            {
                probe.InViewSince = Server.CurrentTime;
                probe.AwaitingShot = true;
            }
            if (!enemyInView) probe.AwaitingShot = false;
            probe.EnemyInView = enemyInView;
        }
        return traces;
    }

    public IEnumerable<string> Describe()
    {
        double minutes = (DateTime.UtcNow - StartedUtc).TotalMinutes;
        yield return $"tierstats minutes={minutes:F1} bots={recordsByName.Count}";
        foreach (var record in recordsByName.Values.OrderBy(record => record.Name))
        {
            var sortedReactions = record.ReactionSeconds.OrderBy(value => value).ToList();
            float medianReaction = sortedReactions.Count > 0 ? sortedReactions[sortedReactions.Count / 2] : float.NaN;
            yield return
                $"tierstat name={record.Name} kills={record.Kills} deaths={record.Deaths} " +
                $"kd={(record.Deaths > 0 ? (double)record.Kills / record.Deaths : record.Kills):F2} hs_pct={(record.Kills > 0 ? 100.0 * record.Headshots / record.Kills : 0):F1} " +
                $"shots={record.Shots} hits={record.Hits} acc_pct={(record.Shots > 0 ? 100.0 * record.Hits / record.Shots : 0):F1} dmg={record.Damage} " +
                $"reaction_median_s={medianReaction:F3} reaction_n={sortedReactions.Count} " +
                $"kill_weapons={string.Join("|", record.KillsByWeapon.OrderByDescending(pair => pair.Value).Select(pair => pair.Key + ":" + pair.Value))}";
        }
    }
}
