using BotControllerApi;

namespace MilkNet;

// CS2 InputBitMask_t values used by the usercmd button planes.
public static class InputButtons
{
    public const ulong Attack = 1UL << 0;
    public const ulong Jump = 1UL << 1;
    public const ulong Duck = 1UL << 2;
    public const ulong Forward = 1UL << 3;
    public const ulong Back = 1UL << 4;
    public const ulong Use = 1UL << 5;
    public const ulong MoveLeft = 1UL << 9;
    public const ulong MoveRight = 1UL << 10;
    public const ulong Attack2 = 1UL << 11;
    public const ulong Reload = 1UL << 13;
    public const ulong Walk = 1UL << 16;

    // Buttons the policy owns. Anything in here that the policy does not hold is suppressed,
    // so stale or native presses cannot leak through while a bot is under our control.
    public const ulong PolicyOwned = Attack | Jump | Duck | Use | Attack2 | Reload | Walk;
}

// One tick of policy output for one bot.
public struct BotCommand
{
    public float Pitch;
    public float Yaw;
    public float ForwardMove;
    public float LeftMove;
    public ulong Buttons;
}

// Owns the BotController control tokens for one bot slot and applies one BotCommand per tick.
// Tokens are cleared natively when the slot's pawn binding changes (death, respawn, reconnect);
// a failed Update call is the signal to rebuild all of them.
public sealed class BotDriver
{
    private const int HoldDurationMilliseconds = 600_000;

    private readonly IBotControllerApi controllerApi;
    public int Slot { get; }
    public nint PawnHandle { get; private set; }

    private long lockToken = -1;
    private long viewToken = -1;
    private long movementToken = -1;
    private long buttonInjectionToken = -1;
    private long suppressionToken = -1;
    private ulong injectedButtons;
    private ulong suppressedButtons;

    // When true (the default), every policy-owned button the policy is not holding is suppressed.
    public bool SuppressUnheldButtons { get; set; } = true;

    public long TokenRebuilds { get; private set; }
    public long ApplyFailures { get; private set; }

    public BotDriver(IBotControllerApi controllerApi, int slot)
    {
        this.controllerApi = controllerApi;
        Slot = slot;
    }

    public bool HasLock => lockToken > 0;

    public bool AcquireNativeLock()
    {
        if (lockToken > 0) return true;
        lockToken = controllerApi.AcquireLock(Slot, LockKind.All);
        return lockToken > 0;
    }

    // Returns false when BotController refused the view/movement tokens (nothing was applied this tick).
    public bool Apply(in BotCommand command, nint currentPawnHandle)
    {
        if (currentPawnHandle != PawnHandle)
        {
            ForgetInputTokens();
            PawnHandle = currentPawnHandle;
        }

        if (viewToken > 0 && !controllerApi.UpdateViewControl(Slot, viewToken, command.Pitch, command.Yaw))
            ForgetInputTokens();
        if (movementToken > 0 && !controllerApi.UpdateUsercmdMovement(Slot, movementToken, command.ForwardMove, command.LeftMove))
            ForgetInputTokens();

        if (viewToken <= 0 || movementToken <= 0)
        {
            TokenRebuilds++;
            viewToken = controllerApi.StartViewControl(Slot, command.Pitch, command.Yaw);
            movementToken = controllerApi.StartUsercmdMovement(Slot, command.ForwardMove, command.LeftMove);
            if (viewToken <= 0 || movementToken <= 0)
            {
                ApplyFailures++;
                return false;
            }
        }

        ulong wantedButtons = command.Buttons & InputButtons.PolicyOwned;
        if (wantedButtons != injectedButtons || (buttonInjectionToken <= 0 && wantedButtons != 0))
        {
            if (buttonInjectionToken > 0) controllerApi.CancelUsercmdInjection(Slot, buttonInjectionToken);
            buttonInjectionToken = wantedButtons != 0 ? controllerApi.InjectUsercmd(Slot, wantedButtons, HoldDurationMilliseconds) : -1;
            injectedButtons = wantedButtons;
        }

        if (!SuppressUnheldButtons)
        {
            if (suppressionToken > 0) controllerApi.CancelUsercmdSuppression(Slot, suppressionToken);
            suppressionToken = -1;
            suppressedButtons = 0;
            return true;
        }
        ulong wantedSuppression = InputButtons.PolicyOwned & ~wantedButtons;
        if (wantedSuppression != suppressedButtons || suppressionToken <= 0)
        {
            long previousSuppressionToken = suppressionToken;
            suppressionToken = controllerApi.StartUsercmdSuppression(Slot, wantedSuppression);
            if (previousSuppressionToken > 0) controllerApi.CancelUsercmdSuppression(Slot, previousSuppressionToken);
            suppressedButtons = wantedSuppression;
        }
        return true;
    }

    // Leaves movement/view to native AI but keeps the lock (used between test phases).
    public void ReleaseInputs()
    {
        if (viewToken > 0) controllerApi.StopViewControl(Slot, viewToken);
        if (movementToken > 0) controllerApi.CancelUsercmdMovement(Slot, movementToken);
        if (buttonInjectionToken > 0) controllerApi.CancelUsercmdInjection(Slot, buttonInjectionToken);
        if (suppressionToken > 0) controllerApi.CancelUsercmdSuppression(Slot, suppressionToken);
        ForgetInputTokens();
    }

    public void ReleaseAll()
    {
        ReleaseInputs();
        if (lockToken > 0) controllerApi.ReleaseLock(Slot, lockToken);
        lockToken = -1;
    }

    private void ForgetInputTokens()
    {
        viewToken = -1;
        movementToken = -1;
        buttonInjectionToken = -1;
        suppressionToken = -1;
        injectedButtons = 0;
        suppressedButtons = 0;
    }
}
