using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Modules.Utils;

namespace MilkNet;

// Read-only helpers over pawn/controller state shared by the test runner, the soak policy and the stats.
public static class GameState
{
    public const float DegreesPerRadian = 180f / MathF.PI;
    public const uint OnGroundFlag = 1; // FL_ONGROUND in m_fFlags

    public static IEnumerable<(CCSPlayerController Controller, CCSPlayerPawn Pawn)> AliveBots()
    {
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsValid || !controller.IsBot || controller.IsHLTV) continue;
            var pawn = controller.PlayerPawn.Value;
            if (pawn == null || !pawn.IsValid || pawn.LifeState != (byte)LifeState_t.LIFE_ALIVE) continue;
            yield return (controller, pawn);
        }
    }

    public static List<(CCSPlayerController Controller, CCSPlayerPawn Pawn)> AlivePlayers()
    {
        var alive = new List<(CCSPlayerController, CCSPlayerPawn)>();
        foreach (var controller in Utilities.GetPlayers())
        {
            if (!controller.IsValid || controller.IsHLTV) continue;
            var pawn = controller.PlayerPawn.Value;
            if (pawn == null || !pawn.IsValid || pawn.LifeState != (byte)LifeState_t.LIFE_ALIVE) continue;
            alive.Add((controller, pawn));
        }
        return alive;
    }

    public static int HumanCount() =>
        Utilities.GetPlayers().Count(controller => controller.IsValid && !controller.IsBot && !controller.IsHLTV &&
                                                   (int)controller.Connected == 0 /* PlayerConnected */);

    // Geometry follows docs/FEATURE-SPEC.md so plugin traces match the offline features:
    // eye = origin + (64 - 18 * duck_amount), chest = eye - 16. Not pawn.ViewOffset.
    public const float StandingEyeHeight = 64f;
    public const float CrouchEyeDrop = 18f;
    public const float ChestBelowEye = 16f;

    public static Vector EyePosition(CCSPlayerPawn pawn)
    {
        var origin = pawn.AbsOrigin!;
        float duckAmount = Math.Clamp(pawn.MovementServices?.As<CCSPlayer_MovementServices>().DuckAmount ?? 0f, 0f, 1f);
        return new Vector(origin.X, origin.Y, origin.Z + StandingEyeHeight - CrouchEyeDrop * duckAmount);
    }

    public static Vector ChestPosition(CCSPlayerPawn pawn)
    {
        var eye = EyePosition(pawn);
        return new Vector(eye.X, eye.Y, eye.Z - ChestBelowEye);
    }

    public static float HorizontalSpeed(CCSPlayerPawn pawn)
    {
        var velocity = pawn.AbsVelocity;
        return MathF.Sqrt(velocity.X * velocity.X + velocity.Y * velocity.Y);
    }

    public static float VelocityYaw(CCSPlayerPawn pawn)
    {
        var velocity = pawn.AbsVelocity;
        return MathF.Atan2(velocity.Y, velocity.X) * DegreesPerRadian;
    }

    public static float AngleDifference(float fromDegrees, float toDegrees)
    {
        float difference = (toDegrees - fromDegrees) % 360f;
        if (difference > 180f) difference -= 360f;
        if (difference < -180f) difference += 360f;
        return difference;
    }

    public static float NormalizeYaw(float yaw) => AngleDifference(0f, yaw);

    public static (float Pitch, float Yaw) AnglesTowards(Vector from, Vector to)
    {
        float deltaX = to.X - from.X, deltaY = to.Y - from.Y, deltaZ = to.Z - from.Z;
        float yaw = MathF.Atan2(deltaY, deltaX) * DegreesPerRadian;
        float pitch = -MathF.Atan2(deltaZ, MathF.Sqrt(deltaX * deltaX + deltaY * deltaY)) * DegreesPerRadian;
        return (pitch, yaw);
    }

    // Fraction of the segment that is free of world geometry (1.0 = clear line of sight).
    public static float TraceFraction(Vector start, Vector end, CCSPlayerPawn ignore)
    {
        var trace = Trace.TraceEndShape(start, end, ignore, new TraceOptions { InteractsWith = Masks.SolidBrushOnly });
        return trace.Fraction;
    }

    public static float FreeDistance(CCSPlayerPawn pawn, float yawDegrees, float maximumDistance)
    {
        var origin = pawn.AbsOrigin!;
        var start = new Vector(origin.X, origin.Y, origin.Z + 36f);
        float radians = yawDegrees / DegreesPerRadian;
        var end = new Vector(start.X + MathF.Cos(radians) * maximumDistance, start.Y + MathF.Sin(radians) * maximumDistance, start.Z);
        return TraceFraction(start, end, pawn) * maximumDistance;
    }
}
