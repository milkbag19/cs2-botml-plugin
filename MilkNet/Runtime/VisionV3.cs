namespace MilkNet.Runtime;

// Spec v3 slice (a): foveated depth vision, the same ray table and depth scaling as pipeline/vision_v3.py
// (golden: spec/golden/vision_v3_golden.json). Rays hit world geometry only (SolidBrushOnly traces), no players.
public static class VisionV3
{
    public const double MaxDepthUnits = 4096.0, DepthScaleUnits = 64.0;
    public static readonly (double Yaw, double Pitch)[] Directions = BuildDirections();
    public static int RayCount => Directions.Length;

    private static (double, double)[] BuildDirections()
    {
        var list = new List<(double, double)>();
        foreach (double pitch in new[] { -3.0, 0.0, 3.0 }) foreach (double yaw in new[] { -3.0, 0.0, 3.0 }) list.Add((yaw, pitch));
        foreach (double radius in new[] { 12.0, 30.0 })
            for (int angle = 0; angle < 360; angle += 45)
                list.Add((Math.Round(radius * Math.Cos(angle * Math.PI / 180.0), 6), Math.Round(radius * Math.Sin(angle * Math.PI / 180.0), 6)));
        foreach (double yaw in new[] { -50.0, 50.0 }) foreach (double pitch in new[] { -20.0, 0.0, 20.0 }) list.Add((yaw, pitch));
        return list.ToArray();
    }

    public static void RayDirections(double viewYaw, double viewPitch, Span<double> worldXyz)
    {
        for (int index = 0; index < Directions.Length; index++)
        {
            double yaw = (viewYaw + Directions[index].Yaw) * Math.PI / 180.0;
            double pitch = Math.Clamp(viewPitch + Directions[index].Pitch, -89.0, 89.0) * Math.PI / 180.0;
            worldXyz[index * 3] = Math.Cos(pitch) * Math.Cos(yaw);
            worldXyz[index * 3 + 1] = Math.Cos(pitch) * Math.Sin(yaw);
            worldXyz[index * 3 + 2] = -Math.Sin(pitch);
        }
    }

    public static double DepthFeature(double distance) =>
        Math.Log(1.0 + Math.Min(distance, MaxDepthUnits) / DepthScaleUnits) / Math.Log(1.0 + MaxDepthUnits / DepthScaleUnits);
}
