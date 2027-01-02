namespace MilkNet;

// Per-tier closed-loop telemetry for P5 tuning, logged per minute (window) and as running totals.
// Tier keys are "pro", "25k", "20k", "avg" for ML bots, "native" for stock bots and "degraded" for ML bots
// that the safety switch handed back to native AI.
public sealed class MlTelemetry
{
    public const float CounterStrafeSpeed = 34f;
    public const double ReactionWindowSeconds = 2.0;
    public const float HiddenAlignDegrees = 5f;
    public const float HiddenAlignMaxDistance = 1500f;
    public const int StuckTicks = 64;
    public const int WallStareTicks = 64;
    public const float WallStareDistance = 48f;

    public sealed class Counters
    {
        public long AliveTicks, Kills, Deaths, Headshots, Shots, Hits, Damage, SlowShots;
        public long StuckTicks, StuckEpisodes, WallStareTicks, WallStareEpisodes;
        public long NearEnemyTicks, HiddenAlignedTicks;
        public long QuietTicks, ActiveTicks;
        public double QuietYawSum, ActiveYawSum;
        public long YawReversals, YawMoves;
        public long EmptyClipTicks;
        public long AimTicks, AimTowardTicks, AimFireTicks;
        public long MoveTicks, MoveChanges, StillTicks;
        public double SpeedSum;
        public double AimBearingSum;
        public long AimOnTargetTicks;
        public readonly List<double> ReactionSeconds = new();
        public readonly List<double> OnsetCrosshairDegrees = new();

        public void Add(Counters other)
        {
            AliveTicks += other.AliveTicks; Kills += other.Kills; Deaths += other.Deaths; Headshots += other.Headshots;
            Shots += other.Shots; Hits += other.Hits; Damage += other.Damage; SlowShots += other.SlowShots;
            StuckTicks += other.StuckTicks; StuckEpisodes += other.StuckEpisodes; WallStareTicks += other.WallStareTicks;
            WallStareEpisodes += other.WallStareEpisodes; NearEnemyTicks += other.NearEnemyTicks; HiddenAlignedTicks += other.HiddenAlignedTicks;
            QuietTicks += other.QuietTicks; ActiveTicks += other.ActiveTicks; QuietYawSum += other.QuietYawSum; ActiveYawSum += other.ActiveYawSum;
            YawReversals += other.YawReversals; YawMoves += other.YawMoves; EmptyClipTicks += other.EmptyClipTicks;
            AimTicks += other.AimTicks; AimTowardTicks += other.AimTowardTicks; AimFireTicks += other.AimFireTicks;
            AimBearingSum += other.AimBearingSum; AimOnTargetTicks += other.AimOnTargetTicks;
            MoveTicks += other.MoveTicks; MoveChanges += other.MoveChanges; StillTicks += other.StillTicks; SpeedSum += other.SpeedSum;
            ReactionSeconds.AddRange(other.ReactionSeconds);
            OnsetCrosshairDegrees.AddRange(other.OnsetCrosshairDegrees);
        }
    }

    // Per-bot detector state (reset on spawn).
    public sealed class BotTrack
    {
        public string Tier = "native";
        public bool EnemyInView;
        public double InViewSince = -1;
        public bool AwaitingShot;
        public int StuckRun, WallStareRun;
        public double LastYawDelta;
    }

    private readonly Dictionary<string, Counters> window = new();
    private readonly Dictionary<string, Counters> totals = new();
    private readonly Dictionary<int, BotTrack> tracksBySlot = new();
    public DateTime StartedUtc { get; private set; } = DateTime.UtcNow;
    public DateTime WindowStartedUtc { get; private set; } = DateTime.UtcNow;

    public Counters For(string tier)
    {
        if (!window.TryGetValue(tier, out var counters)) window[tier] = counters = new Counters();
        return counters;
    }

    public BotTrack Track(int slot, string tier)
    {
        if (!tracksBySlot.TryGetValue(slot, out var track)) tracksBySlot[slot] = track = new BotTrack();
        track.Tier = tier;
        return track;
    }

    public BotTrack? ExistingTrack(int slot) => tracksBySlot.TryGetValue(slot, out var track) ? track : null;

    public void ForgetSlot(int slot) => tracksBySlot.Remove(slot);

    public void ResetDetectors(int slot)
    {
        if (!tracksBySlot.TryGetValue(slot, out var track)) return;
        track.EnemyInView = false;
        track.AwaitingShot = false;
        track.StuckRun = track.WallStareRun = 0;
        track.LastYawDelta = 0;
    }

    public void Reset()
    {
        window.Clear();
        totals.Clear();
        StartedUtc = WindowStartedUtc = DateTime.UtcNow;
    }

    // ---- events ----
    public void OnShot(int slot, float horizontalSpeed, double now)
    {
        var track = ExistingTrack(slot);
        if (track == null) return;
        var counters = For(track.Tier);
        counters.Shots++;
        if (horizontalSpeed < CounterStrafeSpeed) counters.SlowShots++;
        if (track.AwaitingShot)
        {
            double reaction = now - track.InViewSince;
            if (reaction >= 0 && reaction <= ReactionWindowSeconds) counters.ReactionSeconds.Add(reaction);
            track.AwaitingShot = false;
        }
    }

    public void OnHit(int attackerSlot, int damage)
    {
        var track = ExistingTrack(attackerSlot);
        if (track == null) return;
        var counters = For(track.Tier);
        counters.Hits++;
        counters.Damage += damage;
    }

    public void OnKill(int attackerSlot, bool headshot)
    {
        var track = ExistingTrack(attackerSlot);
        if (track == null) return;
        var counters = For(track.Tier);
        counters.Kills++;
        if (headshot) counters.Headshots++;
    }

    public void OnDeath(int victimSlot)
    {
        var track = ExistingTrack(victimSlot);
        if (track == null) return;
        For(track.Tier).Deaths++;
        ResetDetectors(victimSlot);
    }

    // ---- per tick, per alive bot ----
    // inViewNow: some enemy has LOS (head or chest) and its head is inside the view frustum.
    // onsetCrosshairDegrees: crosshair-to-head angle of the nearest such enemy (used at the onset only).
    public void OnVisibility(BotTrack track, bool inViewNow, double onsetCrosshairDegrees, double now)
    {
        if (inViewNow && !track.EnemyInView)
        {
            track.InViewSince = now;
            track.AwaitingShot = true;
            if (!double.IsNaN(onsetCrosshairDegrees)) For(track.Tier).OnsetCrosshairDegrees.Add(onsetCrosshairDegrees);
        }
        if (!inViewNow) track.AwaitingShot = false;
        track.EnemyInView = inViewNow;
    }

    public void OnAliveTick(BotTrack track, bool nearEnemy, bool hiddenAligned, bool emptyClip)
    {
        var counters = For(track.Tier);
        counters.AliveTicks++;
        if (nearEnemy) counters.NearEnemyTicks++;
        if (hiddenAligned) counters.HiddenAlignedTicks++;
        if (emptyClip) counters.EmptyClipTicks++;
    }

    // ML bots only: movement keys held while barely moving, staring at a wall, and view jitter.
    public void OnControlledTick(BotTrack track, bool movingKeys, float horizontalSpeed, double forwardEyeRay, bool enemyInView, double appliedYawDelta)
    {
        var counters = For(track.Tier);
        if (movingKeys && horizontalSpeed < 20f)
        {
            track.StuckRun++;
            if (track.StuckRun == StuckTicks) counters.StuckEpisodes++;
            if (track.StuckRun >= StuckTicks) counters.StuckTicks++;
        }
        else track.StuckRun = 0;
        if (!enemyInView && forwardEyeRay < WallStareDistance)
        {
            track.WallStareRun++;
            if (track.WallStareRun == WallStareTicks) counters.WallStareEpisodes++;
            if (track.WallStareRun >= WallStareTicks) counters.WallStareTicks++;
        }
        else track.WallStareRun = 0;
        double magnitude = Math.Abs(appliedYawDelta);
        if (enemyInView) { counters.ActiveTicks++; counters.ActiveYawSum += magnitude; }
        else { counters.QuietTicks++; counters.QuietYawSum += magnitude; }
        if (magnitude > 0.5)
        {
            counters.YawMoves++;
            if (Math.Abs(track.LastYawDelta) > 0.5 && Math.Sign(track.LastYawDelta) != Math.Sign(appliedYawDelta)) counters.YawReversals++;
            track.LastYawDelta = appliedYawDelta;
        }
    }

    // Aim diagnostics while an enemy is in view: does the view turn toward it, how far off is the crosshair, and
    // how often is the bot within 2 degrees of the head.
    public void OnAim(BotTrack track, double bearing, double elevation, double appliedYawDelta, double appliedPitchDelta, bool fire)
    {
        if (double.IsNaN(bearing)) return;
        var counters = For(track.Tier);
        double error = Math.Sqrt(bearing * bearing + elevation * elevation);
        counters.AimTicks++;
        counters.AimBearingSum += error;
        if (error < 2.0) counters.AimOnTargetTicks++;
        if (fire) counters.AimFireTicks++;
        if (Math.Abs(bearing) > 1.0 && Math.Sign(appliedYawDelta) == Math.Sign(bearing)) counters.AimTowardTicks++;
    }

    public void OnMovement(BotTrack track, float horizontalSpeed, bool moveClassChanged)
    {
        var counters = For(track.Tier);
        counters.MoveTicks++;
        counters.SpeedSum += horizontalSpeed;
        if (horizontalSpeed < 20f) counters.StillTicks++;
        if (moveClassChanged) counters.MoveChanges++;
    }

    // ---- reporting ----
    private static double Median(List<double> values)
    {
        if (values.Count == 0) return double.NaN;
        var sorted = values.OrderBy(value => value).ToList();
        return sorted[sorted.Count / 2];
    }

    public static string Describe(string tier, Counters counters)
    {
        double Percent(long part, long whole) => whole > 0 ? 100.0 * part / whole : double.NaN;
        return $"tier={tier} kills={counters.Kills} deaths={counters.Deaths} kd={(counters.Deaths > 0 ? (double)counters.Kills / counters.Deaths : counters.Kills):F2} " +
               $"hs_pct={Percent(counters.Headshots, counters.Kills):F1} shots={counters.Shots} acc_pct={Percent(counters.Hits, counters.Shots):F1} " +
               $"reaction_median_s={Median(counters.ReactionSeconds):F3} reaction_n={counters.ReactionSeconds.Count} " +
               $"onset_crosshair_median_deg={Median(counters.OnsetCrosshairDegrees):F1} " +
               $"counter_strafe_pct={Percent(counters.SlowShots, counters.Shots):F1} " +
               $"stuck_pct={Percent(counters.StuckTicks, counters.AliveTicks):F2} stuck_episodes={counters.StuckEpisodes} " +
               $"wallstare_pct={Percent(counters.WallStareTicks, counters.AliveTicks):F2} wallstare_episodes={counters.WallStareEpisodes} " +
               $"quiet_yaw_deg_per_tick={(counters.QuietTicks > 0 ? counters.QuietYawSum / counters.QuietTicks : double.NaN):F3} " +
               $"active_yaw_deg_per_tick={(counters.ActiveTicks > 0 ? counters.ActiveYawSum / counters.ActiveTicks : double.NaN):F3} " +
               $"yaw_reversal_pct={Percent(counters.YawReversals, counters.YawMoves):F1} " +
               $"hidden_aligned_pct={Percent(counters.HiddenAlignedTicks, counters.NearEnemyTicks):F2} " +
               $"aim_toward_pct={Percent(counters.AimTowardTicks, counters.AimTicks):F1} aim_error_mean_deg={(counters.AimTicks > 0 ? counters.AimBearingSum / counters.AimTicks : double.NaN):F1} " +
               $"aim_on_target_pct={Percent(counters.AimOnTargetTicks, counters.AimTicks):F1} fire_in_view_pct={Percent(counters.AimFireTicks, counters.AimTicks):F1} " +
               $"mean_speed={(counters.MoveTicks > 0 ? counters.SpeedSum / counters.MoveTicks : double.NaN):F0} still_pct={Percent(counters.StillTicks, counters.MoveTicks):F1} " +
               $"move_change_pct={Percent(counters.MoveChanges, counters.MoveTicks):F1} " +
               $"empty_clip_pct={Percent(counters.EmptyClipTicks, counters.AliveTicks):F2} alive_min={counters.AliveTicks / 3840.0:F1}";
    }

    // Folds the window into the totals and returns one line per tier for the window and for the totals.
    public IEnumerable<string> RollWindow()
    {
        double windowMinutes = (DateTime.UtcNow - WindowStartedUtc).TotalMinutes;
        double totalMinutes = (DateTime.UtcNow - StartedUtc).TotalMinutes;
        var lines = new List<string>();
        foreach (var (tier, counters) in window.OrderBy(pair => pair.Key))
        {
            lines.Add($"telemetry window_min={windowMinutes:F1} {Describe(tier, counters)}");
            if (!totals.TryGetValue(tier, out var total)) totals[tier] = total = new Counters();
            total.Add(counters);
        }
        foreach (var (tier, counters) in totals.OrderBy(pair => pair.Key))
            lines.Add($"telemetry_total minutes={totalMinutes:F1} {Describe(tier, counters)}");
        window.Clear();
        WindowStartedUtc = DateTime.UtcNow;
        return lines;
    }

    public Dictionary<string, Counters> TotalsSnapshot()
    {
        var snapshot = new Dictionary<string, Counters>();
        foreach (var (tier, counters) in totals) { var copy = new Counters(); copy.Add(counters); snapshot[tier] = copy; }
        foreach (var (tier, counters) in window)
        {
            if (!snapshot.TryGetValue(tier, out var copy)) snapshot[tier] = copy = new Counters();
            copy.Add(counters);
        }
        return snapshot;
    }
}
