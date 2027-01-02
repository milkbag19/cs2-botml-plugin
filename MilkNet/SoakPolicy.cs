using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Modules.Utils;

namespace MilkNet;

// Hand-written stand-in for the learned policy, used only to exercise every actuator for hours:
// turn toward the nearest enemy in line of sight at a capped turn rate, fire when on target,
// strafe while engaging, crouch on some engagements, wander and jump when blocked otherwise.
// It is deliberately simple; the point of the soak is stability and cost, not skill.
public sealed class SoakPolicy
{
    private const float MaximumTurnDegreesPerTick = 9f;
    private const float FireConeDegrees = 2.5f;
    private const float MaximumEngageDistance = 3000f;
    private const int StrafeSwitchTicks = 28;

    private sealed class PolicyState
    {
        public float Yaw;
        public float Pitch;
        public bool Initialised;
        public int StrafeSign = 1;
        public int TicksUntilStrafeSwitch = StrafeSwitchTicks;
        public int BlockedTicks;
        public bool CrouchThisEngagement;
        public bool WasEngaging;
    }

    private readonly Dictionary<int, PolicyState> statesBySlot = new();
    private readonly Random random = new(12345);
    public long TracesThisWindow { get; set; }

    public void Forget(int slot) => statesBySlot.Remove(slot);

    public BotCommand Decide(CCSPlayerController self, CCSPlayerPawn selfPawn, List<(CCSPlayerController Controller, CCSPlayerPawn Pawn)> alivePlayers)
    {
        if (!statesBySlot.TryGetValue(self.Slot, out var state))
        {
            state = new PolicyState();
            statesBySlot[self.Slot] = state;
        }
        if (!state.Initialised)
        {
            state.Yaw = selfPawn.EyeAngles.Y;
            state.Pitch = 0f;
            state.Initialised = true;
        }

        var eye = GameState.EyePosition(selfPawn);
        Vector? target = null;
        float bestDistance = MaximumEngageDistance;
        foreach (var (otherController, otherPawn) in alivePlayers)
        {
            if (otherController.Slot == self.Slot) continue;
            var chest = GameState.ChestPosition(otherPawn);
            float distance = (chest - eye).Length();
            if (distance >= bestDistance) continue;
            TracesThisWindow++;
            if (GameState.TraceFraction(eye, chest, selfPawn) < 0.99f) continue;
            bestDistance = distance;
            target = chest;
        }

        var command = new BotCommand();
        if (target != null)
        {
            var (desiredPitch, desiredYaw) = GameState.AnglesTowards(eye, target);
            float yawStep = Math.Clamp(GameState.AngleDifference(state.Yaw, desiredYaw), -MaximumTurnDegreesPerTick, MaximumTurnDegreesPerTick);
            float pitchStep = Math.Clamp(desiredPitch - state.Pitch, -MaximumTurnDegreesPerTick, MaximumTurnDegreesPerTick);
            state.Yaw = GameState.NormalizeYaw(state.Yaw + yawStep);
            state.Pitch = Math.Clamp(state.Pitch + pitchStep, -89f, 89f);
            bool onTarget = MathF.Abs(GameState.AngleDifference(state.Yaw, desiredYaw)) < FireConeDegrees &&
                            MathF.Abs(desiredPitch - state.Pitch) < FireConeDegrees;
            if (!state.WasEngaging) state.CrouchThisEngagement = random.NextDouble() < 0.3;
            state.WasEngaging = true;
            if (--state.TicksUntilStrafeSwitch <= 0)
            {
                state.StrafeSign = -state.StrafeSign;
                state.TicksUntilStrafeSwitch = StrafeSwitchTicks + random.Next(0, 16);
            }
            command.LeftMove = state.CrouchThisEngagement ? 0f : state.StrafeSign;
            if (onTarget) command.Buttons |= InputButtons.Attack;
            if (state.CrouchThisEngagement) command.Buttons |= InputButtons.Duck;
        }
        else
        {
            state.WasEngaging = false;
            state.Pitch *= 0.9f;
            command.ForwardMove = 1f;
            if (GameState.HorizontalSpeed(selfPawn) < 40f) state.BlockedTicks++;
            else state.BlockedTicks = 0;
            if (state.BlockedTicks > 16)
            {
                state.Yaw = GameState.NormalizeYaw(state.Yaw + 60f + random.Next(0, 120));
                state.BlockedTicks = 0;
                command.Buttons |= InputButtons.Jump;
            }
        }

        command.Yaw = state.Yaw;
        command.Pitch = state.Pitch;
        return command;
    }
}
