using CounterStrikeSharp.API.Core;

namespace MilkNet;

// Scripted control test: every alive bot is locked (native Update + Upkeep superseded) and driven
// through a fixed sequence of phases. Each phase samples its last ticks and counts weapon_fire /
// player_jump events from the controlled bots, then logs one result line.
public sealed class SelfTest
{
    private sealed record Phase(
        string Name,
        int DurationTicks,
        Func<BotState, int, BotCommand> CommandForTick,
        bool SuppressUnheldButtons = true,
        bool DriveInputs = true,
        int SampleTicks = 24,
        string Expectation = "");

    public sealed class BotState
    {
        public int Slot;
        public string Name = "";
        public float OpenYaw;
        public float CommandedYaw;
        public float CommandedPitch;
        public float ExpectedMoveYaw = float.NaN;
        public readonly List<float> SpeedSamples = new();
        public readonly List<float> HeadingErrorSamples = new();
        public readonly List<float> YawErrorSamples = new();
        public readonly List<float> PitchErrorSamples = new();
        public readonly List<float> DuckSamples = new();
        public float MaxVerticalSpeed;
        public int WeaponFireEvents;
        public int JumpEvents;
        public int Takeoffs;
        public bool WasOnGround = true;
    }

    private readonly Func<int, BotDriver> driverForSlot;
    private readonly MilkNetLog log;
    private readonly List<Phase> phases;
    private readonly Dictionary<int, BotState> botStates = new();
    private int phaseIndex = -1;
    private int tickInPhase;

    public bool Running => phaseIndex >= 0 && phaseIndex < phases.Count;
    public List<string> ResultLines { get; } = new();

    public SelfTest(Func<int, BotDriver> driverForSlot, MilkNetLog log)
    {
        this.driverForSlot = driverForSlot;
        this.log = log;
        phases = BuildPhases();
    }

    private static BotCommand Still(BotState bot, float pitch, float yaw, ulong buttons = 0)
    {
        bot.CommandedPitch = pitch;
        bot.CommandedYaw = yaw;
        bot.ExpectedMoveYaw = float.NaN;
        return new BotCommand { Pitch = pitch, Yaw = yaw, Buttons = buttons };
    }

    private static BotCommand Move(BotState bot, float yaw, float forward, float left, float expectedMoveYaw, ulong buttons = 0)
    {
        bot.CommandedPitch = 0f;
        bot.CommandedYaw = yaw;
        bot.ExpectedMoveYaw = expectedMoveYaw;
        return new BotCommand { Pitch = 0f, Yaw = yaw, ForwardMove = forward, LeftMove = left, Buttons = buttons };
    }

    private static List<Phase> BuildPhases()
    {
        const int JumpPeriodTicks = 64;
        const int TapPeriodTicks = 16;
        return new List<Phase>
        {
            new("lock_only_no_inputs", 192, (bot, tick) => default, DriveInputs: false, SampleTicks: 192,
                Expectation: "AI paused, no input tokens: weapon_fire should be ~0 (leak check)"),
            new("view_yaw_open", 64, (bot, tick) => Still(bot, 0f, bot.OpenYaw), Expectation: "eye yaw error ~0"),
            new("view_yaw_plus90", 64, (bot, tick) => Still(bot, 0f, GameState.NormalizeYaw(bot.OpenYaw + 90f))),
            new("view_yaw_minus90", 64, (bot, tick) => Still(bot, 0f, GameState.NormalizeYaw(bot.OpenYaw - 90f))),
            new("view_yaw_plus180", 64, (bot, tick) => Still(bot, 0f, GameState.NormalizeYaw(bot.OpenYaw + 180f))),
            new("view_pitch_up45", 64, (bot, tick) => Still(bot, -45f, bot.OpenYaw), Expectation: "pitch error ~0"),
            new("view_pitch_down45", 64, (bot, tick) => Still(bot, 45f, bot.OpenYaw)),
            new("view_sweep_per_tick", 128, (bot, tick) => Still(bot, 10f * MathF.Sin(tick / 10f), GameState.NormalizeYaw(bot.OpenYaw + 3f * tick)),
                SampleTicks: 96, Expectation: "yaw changes 3 deg every tick, error stays ~0"),
            new("run_forward", 96, (bot, tick) => Move(bot, bot.OpenYaw, 1f, 0f, bot.OpenYaw),
                Expectation: "~250 u/s along yaw (knife/rifle speed cap)"),
            new("run_back", 96, (bot, tick) => Move(bot, bot.OpenYaw, -1f, 0f, GameState.NormalizeYaw(bot.OpenYaw + 180f))),
            new("strafe_left", 96, (bot, tick) => Move(bot, GameState.NormalizeYaw(bot.OpenYaw - 90f), 0f, 1f, bot.OpenYaw),
                Expectation: "moves at yaw+90"),
            new("strafe_right", 96, (bot, tick) => Move(bot, GameState.NormalizeYaw(bot.OpenYaw - 90f), 0f, -1f, GameState.NormalizeYaw(bot.OpenYaw + 180f))),
            new("walk_forward", 96, (bot, tick) => Move(bot, bot.OpenYaw, 1f, 0f, bot.OpenYaw, InputButtons.Walk),
                Expectation: "~52% of run speed"),
            new("crouch_walk_back", 96, (bot, tick) => Move(bot, bot.OpenYaw, -1f, 0f, GameState.NormalizeYaw(bot.OpenYaw + 180f), InputButtons.Duck),
                Expectation: "duck=1, ~34% of run speed"),
            new("crouch_still", 64, (bot, tick) => Still(bot, 0f, bot.OpenYaw, InputButtons.Duck), Expectation: "duck amount 1.0"),
            new("stand_still", 64, (bot, tick) => Still(bot, 0f, bot.OpenYaw), Expectation: "duck amount 0, speed 0"),
            new("jump_3tick_press_every_64", JumpPeriodTicks * 5, (bot, tick) =>
                    Still(bot, 0f, bot.OpenYaw, tick % JumpPeriodTicks < 3 ? InputButtons.Jump : 0UL),
                SampleTicks: JumpPeriodTicks * 5, Expectation: "5 player_jump events per bot"),
            new("jump_1tick_press_every_64", JumpPeriodTicks * 5, (bot, tick) =>
                    Still(bot, 0f, bot.OpenYaw, tick % JumpPeriodTicks == 0 ? InputButtons.Jump : 0UL),
                SampleTicks: JumpPeriodTicks * 5, Expectation: "5 player_jump events per bot"),
            new("fire_released_no_suppression", 192, (bot, tick) => Still(bot, 60f, bot.OpenYaw), SuppressUnheldButtons: false,
                SampleTicks: 192, Expectation: "inputs driven, attack not injected, no suppression: leak check"),
            new("fire_held", 192, (bot, tick) => Still(bot, 60f, bot.OpenYaw, InputButtons.Attack), SampleTicks: 192,
                Expectation: "AK 600 rpm => ~30 weapon_fire per bot in 3 s"),
            new("fire_released_suppressed", 192, (bot, tick) => Still(bot, 60f, bot.OpenYaw), SampleTicks: 192,
                Expectation: "0 weapon_fire"),
            new("fire_tap_1tick_every_16", 192, (bot, tick) =>
                    Still(bot, 60f, bot.OpenYaw, tick % TapPeriodTicks == 0 ? InputButtons.Attack : 0UL),
                SampleTicks: 192, Expectation: "12 weapon_fire per bot (one shot per 1-tick press)"),
        };
    }

    public void Start()
    {
        botStates.Clear();
        ResultLines.Clear();
        foreach (var (controller, pawn) in GameState.AliveBots())
        {
            var driver = driverForSlot(controller.Slot);
            if (!driver.AcquireNativeLock())
            {
                log.Write($"selftest: lock failed slot={controller.Slot}");
                continue;
            }
            float bestYaw = 0f, bestDistance = -1f;
            for (int direction = 0; direction < 16; direction++)
            {
                float yaw = GameState.NormalizeYaw(direction * 22.5f);
                float forwardRoom = GameState.FreeDistance(pawn, yaw, 1000f);
                float backRoom = GameState.FreeDistance(pawn, yaw + 180f, 300f);
                float score = forwardRoom + 0.5f * backRoom;
                if (score > bestDistance) { bestDistance = score; bestYaw = yaw; }
            }
            botStates[controller.Slot] = new BotState { Slot = controller.Slot, Name = controller.PlayerName, OpenYaw = bestYaw };
            log.Write($"selftest: bot slot={controller.Slot} name={controller.PlayerName} open_yaw={bestYaw:F1} room={bestDistance:F0} weapon={pawn.WeaponServices?.ActiveWeapon.Value?.DesignerName}");
        }
        phaseIndex = 0;
        tickInPhase = 0;
        log.Write($"selftest: start bots={botStates.Count} phases={phases.Count}");
    }

    public void OnWeaponFire(int slot)
    {
        if (Running && botStates.TryGetValue(slot, out var bot) && InSampleWindow()) bot.WeaponFireEvents++;
    }

    public void OnJump(int slot)
    {
        if (Running && botStates.TryGetValue(slot, out var bot) && InSampleWindow()) bot.JumpEvents++;
    }

    private bool InSampleWindow() => tickInPhase >= phases[phaseIndex].DurationTicks - phases[phaseIndex].SampleTicks;

    public void Tick()
    {
        if (!Running) return;
        var phase = phases[phaseIndex];
        foreach (var (controller, pawn) in GameState.AliveBots())
        {
            if (!botStates.TryGetValue(controller.Slot, out var bot)) continue;
            var driver = driverForSlot(controller.Slot);
            if (InSampleWindow() && tickInPhase > 0) Sample(bot, pawn);
            if (!phase.DriveInputs)
            {
                driver.ReleaseInputs();
                continue;
            }
            driver.SuppressUnheldButtons = phase.SuppressUnheldButtons;
            var command = phase.CommandForTick(bot, tickInPhase);
            driver.Apply(command, pawn.Handle);
        }

        tickInPhase++;
        if (tickInPhase < phase.DurationTicks) return;
        ReportPhase(phase);
        phaseIndex++;
        tickInPhase = 0;
        foreach (var bot in botStates.Values) ResetSamples(bot);
        if (!Running)
        {
            log.Write("selftest: done");
            foreach (var bot in botStates.Values) driverForSlot(bot.Slot).ReleaseAll();
        }
    }

    private static void Sample(BotState bot, CCSPlayerPawn pawn)
    {
        bot.SpeedSamples.Add(GameState.HorizontalSpeed(pawn));
        if (!float.IsNaN(bot.ExpectedMoveYaw) && GameState.HorizontalSpeed(pawn) > 20f)
            bot.HeadingErrorSamples.Add(MathF.Abs(GameState.AngleDifference(bot.ExpectedMoveYaw, GameState.VelocityYaw(pawn))));
        // The command applied this tick is simulated on the next usercmd, so compare against the
        // previous tick's command (already stored in bot.Commanded* before this tick's Apply).
        bot.YawErrorSamples.Add(MathF.Abs(GameState.AngleDifference(bot.CommandedYaw, pawn.EyeAngles.Y)));
        bot.PitchErrorSamples.Add(MathF.Abs(bot.CommandedPitch - pawn.EyeAngles.X));
        var movementServices = pawn.MovementServices?.As<CCSPlayer_MovementServices>();
        if (movementServices != null) bot.DuckSamples.Add(movementServices.DuckAmount);
        bot.MaxVerticalSpeed = MathF.Max(bot.MaxVerticalSpeed, pawn.AbsVelocity.Z);
        bool onGround = (pawn.Flags & GameState.OnGroundFlag) != 0;
        if (bot.WasOnGround && !onGround && pawn.AbsVelocity.Z > 150f) bot.Takeoffs++;
        bot.WasOnGround = onGround;
    }

    private static void ResetSamples(BotState bot)
    {
        bot.SpeedSamples.Clear();
        bot.HeadingErrorSamples.Clear();
        bot.YawErrorSamples.Clear();
        bot.PitchErrorSamples.Clear();
        bot.DuckSamples.Clear();
        bot.MaxVerticalSpeed = 0f;
        bot.WeaponFireEvents = 0;
        bot.JumpEvents = 0;
        bot.Takeoffs = 0;
        bot.WasOnGround = true;
    }

    private static float Median(IEnumerable<float> values)
    {
        var sorted = values.OrderBy(value => value).ToList();
        return sorted.Count == 0 ? float.NaN : sorted[sorted.Count / 2];
    }

    private void ReportPhase(Phase phase)
    {
        var bots = botStates.Values.ToList();
        var medianSpeedPerBot = bots.Select(bot => Median(bot.SpeedSamples)).Where(value => !float.IsNaN(value)).ToList();
        var movingBots = bots.Where(bot => bot.HeadingErrorSamples.Count > 0).ToList();
        string line =
            $"phase={phase.Name} bots={bots.Count} " +
            $"speed_median={Median(medianSpeedPerBot):F1} speed_min_bot={(medianSpeedPerBot.Count > 0 ? medianSpeedPerBot.Min() : float.NaN):F1} speed_max_bot={(medianSpeedPerBot.Count > 0 ? medianSpeedPerBot.Max() : float.NaN):F1} " +
            $"heading_err_median={Median(movingBots.Select(bot => Median(bot.HeadingErrorSamples))):F1} moving_bots={movingBots.Count} " +
            $"yaw_err_median={Median(bots.Select(bot => Median(bot.YawErrorSamples))):F3} yaw_err_max={bots.SelectMany(bot => bot.YawErrorSamples).DefaultIfEmpty(float.NaN).Max():F3} " +
            $"pitch_err_median={Median(bots.Select(bot => Median(bot.PitchErrorSamples))):F3} " +
            $"duck_median={Median(bots.Select(bot => Median(bot.DuckSamples))):F2} max_vz={bots.Select(bot => bot.MaxVerticalSpeed).DefaultIfEmpty(0f).Max():F0} " +
            $"weapon_fire_total={bots.Sum(bot => bot.WeaponFireEvents)} weapon_fire_per_bot=[{string.Join(",", bots.Select(bot => bot.WeaponFireEvents))}] " +
            $"jumps_total={bots.Sum(bot => bot.JumpEvents)} jumps_per_bot=[{string.Join(",", bots.Select(bot => bot.JumpEvents))}] " +
            $"takeoffs_per_bot=[{string.Join(",", bots.Select(bot => bot.Takeoffs))}] " +
            $"expect=\"{phase.Expectation}\"";
        ResultLines.Add(line);
        log.Write("selftest: " + line);
    }

    public void Abort()
    {
        if (!Running) return;
        phaseIndex = phases.Count;
        foreach (var bot in botStates.Values) driverForSlot(bot.Slot).ReleaseAll();
        log.Write("selftest: aborted");
    }
}
