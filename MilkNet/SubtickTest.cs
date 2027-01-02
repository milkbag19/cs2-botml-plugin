using BotControllerApi;
using CounterStrikeSharp.API;

namespace MilkNet;

// Sub-tick probe. The live control API (inject/movement/view) has no sub-tick entry point;
// sub-tick moves only reach the simulation through BotController's replay path. This test:
//   1. holds one bot still under our control and records 128 ticks of it,
//   2. replays the clip unmodified (expect 0 player_jump),
//   3. replays it again with three sub-tick jump presses added (when = 0.5) and the
//      button planes left untouched (expect 3 player_jump if sub-tick moves are simulated).
public sealed class SubtickTest
{
    private const int RecordTicks = 128;
    private static readonly int[] JumpTicks = { 32, 64, 96 };

    private enum Stage { Holding, Recording, ReplayPlain, ReplaySubtick, Done }

    private readonly IBotControllerApi controllerApi;
    private readonly BotDriver driver;
    private readonly int slot;
    private readonly MilkNetLog log;
    private Stage stage = Stage.Done;
    private int ticksInStage;
    private RecordingClip? recordedClip;
    private int jumpsThisStage;
    private int upwardImpulsesThisStage;
    private bool wasRising;

    public bool Running => stage != Stage.Done;

    public SubtickTest(IBotControllerApi controllerApi, BotDriver driver, int slot, MilkNetLog log)
    {
        this.controllerApi = controllerApi;
        this.driver = driver;
        this.slot = slot;
        this.log = log;
    }

    public void Start()
    {
        if (!driver.AcquireNativeLock()) { log.Write($"subtick: lock failed slot={slot}"); return; }
        stage = Stage.Holding;
        ticksInStage = 0;
        log.Write($"subtick: start slot={slot}");
    }

    public void OnJump(int jumpSlot)
    {
        if (Running && jumpSlot == slot) jumpsThisStage++;
    }

    public void Abort()
    {
        if (!Running) return;
        controllerApi.StopReplay(slot);
        controllerApi.StopRecord(slot);
        driver.ReleaseAll();
        stage = Stage.Done;
        log.Write("subtick: aborted");
    }

    private CounterStrikeSharp.API.Core.CCSPlayerPawn? Pawn() =>
        Utilities.GetPlayerFromSlot(slot)?.PlayerPawn.Value is { IsValid: true } pawn ? pawn : null;

    public void Tick()
    {
        var pawn = Pawn();
        if (pawn == null) { log.Write("subtick: pawn lost"); Abort(); return; }
        ticksInStage++;
        bool rising = pawn.AbsVelocity.Z > 150f;
        if (rising && !wasRising) upwardImpulsesThisStage++;
        wasRising = rising;
        switch (stage)
        {
            case Stage.Holding:
                driver.Apply(new BotCommand { Pitch = 0f, Yaw = pawn.EyeAngles.Y }, pawn.Handle);
                if (ticksInStage < 32) return;
                bool started = controllerApi.StartRecord(slot, RecordStart.StopAfter(RecordTicks));
                log.Write($"subtick: start_record ok={started}");
                if (!started) { Abort(); return; }
                Advance(Stage.Recording);
                return;

            case Stage.Recording:
                driver.Apply(new BotCommand { Pitch = 0f, Yaw = pawn.EyeAngles.Y }, pawn.Handle);
                if (controllerApi.IsRecording(slot) && ticksInStage < RecordTicks + 64) return;
                recordedClip = controllerApi.GetClip(slot);
                controllerApi.StopRecord(slot);
                if (recordedClip == null) { log.Write("subtick: no clip"); Abort(); return; }
                log.Write($"subtick: clip ticks={recordedClip.Ticks.Length} subticks={recordedClip.Subticks.Length} commands={recordedClip.Commands.Length} " +
                          $"input_history_bytes={recordedClip.InputHistory.Length} recorded_ticks={controllerApi.RecordedTickCount(slot)}");
                driver.ReleaseInputs();
                if (!BeginReplay(recordedClip, "plain")) { Abort(); return; }
                Advance(Stage.ReplayPlain);
                return;

            case Stage.ReplayPlain:
            case Stage.ReplaySubtick:
                if (controllerApi.IsReplaying(slot) && ticksInStage < recordedClip!.Ticks.Length + 64) return;
                log.Write($"subtick: replay_{(stage == Stage.ReplayPlain ? "plain" : "with_subtick_jumps")} done ticks={ticksInStage} player_jump_events={jumpsThisStage} upward_impulses={upwardImpulsesThisStage} " +
                          $"expected={(stage == Stage.ReplayPlain ? 0 : JumpTicks.Length)}");
                controllerApi.StopReplay(slot);
                if (stage == Stage.ReplayPlain)
                {
                    if (!BeginReplay(WithSubtickJumps(recordedClip!), "with_subtick_jumps")) { Abort(); return; }
                    Advance(Stage.ReplaySubtick);
                    return;
                }
                driver.ReleaseAll();
                stage = Stage.Done;
                log.Write("subtick: done");
                return;
        }
    }

    private void Advance(Stage next)
    {
        stage = next;
        ticksInStage = 0;
        jumpsThisStage = 0;
        upwardImpulsesThisStage = 0;
    }

    private bool BeginReplay(RecordingClip clip, string label)
    {
        var pawn = Pawn();
        bool registered = pawn != null && controllerApi.SetReplayPawn(slot, pawn.Handle);
        bool loaded = controllerApi.LoadReplay(slot, clip);
        bool started = loaded && controllerApi.StartReplay(slot);
        log.Write($"subtick: replay_{label} register={registered} load={loaded} start={started} subticks={clip.Subticks.Length}");
        return started;
    }

    // Adds one sub-tick jump press (when = 0.5) to each chosen tick and a release on the following tick.
    private static RecordingClip WithSubtickJumps(RecordingClip clip)
    {
        var ticks = (ReplayTick[])clip.Ticks.Clone();
        var subticks = new List<SubtickMove>();
        int sourceIndex = 0;
        for (int tickIndex = 0; tickIndex < ticks.Length; tickIndex++)
        {
            int recordedCount = (int)ticks[tickIndex].NumSubtick;
            for (int index = 0; index < recordedCount; index++) subticks.Add(clip.Subticks[sourceIndex++]);
            bool press = JumpTicks.Contains(tickIndex);
            bool release = JumpTicks.Contains(tickIndex - 1);
            if (press) subticks.Add(new SubtickMove { When = 0.5f, Button = InputButtons.Jump, Pressed = 1f });
            if (release) subticks.Add(new SubtickMove { When = 0.25f, Button = InputButtons.Jump, Pressed = 0f });
            ticks[tickIndex].NumSubtick = (uint)(recordedCount + (press ? 1 : 0) + (release ? 1 : 0));
        }
        return new RecordingClip(ticks, subticks.ToArray(), clip.Commands, clip.InputHistory);
    }
}
