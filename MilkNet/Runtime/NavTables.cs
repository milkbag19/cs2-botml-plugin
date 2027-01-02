namespace MilkNet.Runtime;

// Spec v2.3 navigation and known-angle tables for one map (pipeline/nav_tables.py writes data/nav/<map>.bin).
public sealed class NavTables
{
    public const int Areas = 3, Angles = 3;
    public int Width, Height;
    public double OriginX, OriginY, Cell;
    public ushort[][] Distances = new ushort[Areas][];
    public byte[][] Steps = new byte[Areas][];
    public float[] AngleYaw = Array.Empty<float>(), AnglePitch = Array.Empty<float>(), AngleWeight = Array.Empty<float>();

    public static NavTables? Load(string path)
    {
        if (!File.Exists(path)) return null;
        using var reader = new BinaryReader(File.OpenRead(path));
        var tables = new NavTables { Width = reader.ReadInt32(), Height = reader.ReadInt32() };
        tables.OriginX = reader.ReadSingle();
        tables.OriginY = reader.ReadSingle();
        tables.Cell = reader.ReadSingle();
        int cells = tables.Width * tables.Height;
        for (int area = 0; area < Areas; area++)
        {
            tables.Distances[area] = new ushort[cells];
            for (int index = 0; index < cells; index++) tables.Distances[area][index] = reader.ReadUInt16();
            tables.Steps[area] = reader.ReadBytes(cells);
        }
        float[] Floats() { var values = new float[cells * Angles]; for (int index = 0; index < values.Length; index++) values[index] = reader.ReadSingle(); return values; }
        tables.AngleYaw = Floats();
        tables.AnglePitch = Floats();
        tables.AngleWeight = Floats();
        return tables;
    }

    public bool Walkable(int cellX, int cellY) => cellX >= 0 && cellX < Width && cellY >= 0 && cellY < Height && Distances[0][cellY * Width + cellX] != 65535;

    // Writes the 27-float spec v2.3 block (pipeline/features_v2.py nav_features) for one player state.
    public void Features(PlayerSnapshot own, Span<float> destination)
    {
        destination.Clear();
        int cellX = (int)Math.Floor((own.Origin.X - OriginX) / Cell), cellY = (int)Math.Floor((own.Origin.Y - OriginY) / Cell);
        if (cellX < 0 || cellX >= Width || cellY < 0 || cellY >= Height) return;
        int cell = cellY * Width + cellX;
        for (int area = 0; area < Areas; area++)
        {
            int distance = Distances[area][cell], step = Steps[area][cell];
            if (distance == 65535) continue;
            double heading = step < 8 ? FeatureExtractor.WrapDegrees(step * 45.0 - own.Yaw) * Math.PI / 180.0 : 0.0;
            destination[area * 4] = 1f;
            destination[area * 4 + 1] = (float)Math.Sin(heading);
            destination[area * 4 + 2] = (float)Math.Cos(heading);
            destination[area * 4 + 3] = (float)Math.Min(distance / 64.0, 1.0);
        }
        for (int slot = 0; slot < Angles; slot++)
        {
            double weight = AngleWeight[cell * Angles + slot];
            if (weight <= 0) continue;
            double relativeYaw = FeatureExtractor.WrapDegrees(AngleYaw[cell * Angles + slot] - own.Yaw) * Math.PI / 180.0;
            double elevation = (own.Pitch - AnglePitch[cell * Angles + slot]) / FeatureSpec.ElevationScaleDegrees;
            int slotBase = Areas * 4 + slot * 5;
            destination[slotBase] = 1f;
            destination[slotBase + 1] = (float)Math.Sin(relativeYaw);
            destination[slotBase + 2] = (float)Math.Cos(relativeYaw);
            destination[slotBase + 3] = (float)Math.Clamp(elevation, -2.0, 2.0);
            destination[slotBase + 4] = (float)weight;
        }
    }
}
