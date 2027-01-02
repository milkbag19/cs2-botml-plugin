using System.Text.Json;

namespace MilkNet;

// Deathmatch loadout for learned bots (interim until a learned buy head): at each spawn a primary and a secondary drawn from
// the pros' weapon time per map and side (data/dm_loadouts.json, pipeline/dm_loadouts.py), own-team buy menu only.
public sealed class DmLoadout
{
    private readonly Dictionary<string, Dictionary<string, Dictionary<string, Dictionary<string, double>>>> maps = new();
    private Dictionary<string, Dictionary<string, Dictionary<string, double>>> fallback = new();
    private readonly Random random = new();
    private readonly Dictionary<string, int> givenCounts = new();
    public int Given { get; private set; }

    public static DmLoadout? Load(string path)
    {
        if (!File.Exists(path)) return null;
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        var loadout = new DmLoadout();
        static Dictionary<string, Dictionary<string, Dictionary<string, double>>> ReadSides(JsonElement sides) =>
            sides.EnumerateObject().ToDictionary(side => side.Name, side => side.Value.EnumerateObject().ToDictionary(
                slot => slot.Name, slot => slot.Value.EnumerateObject().ToDictionary(weapon => weapon.Name, weapon => weapon.Value.GetDouble())));
        foreach (var map in document.RootElement.GetProperty("maps").EnumerateObject()) loadout.maps[map.Name] = ReadSides(map.Value);
        loadout.fallback = ReadSides(document.RootElement.GetProperty("default"));
        return loadout;
    }

    public Dictionary<string, double> Expected(string map, int team, string slot)
    {
        var sides = maps.TryGetValue(map, out var forMap) ? forMap : fallback;
        return sides.TryGetValue(team.ToString(), out var side) && side.TryGetValue(slot, out var weights) ? weights : new Dictionary<string, double>();
    }

    private string? Draw(Dictionary<string, double> weights)
    {
        double roll = random.NextDouble() * weights.Values.Sum();
        foreach (var (weapon, weight) in weights)
        {
            roll -= weight;
            if (roll <= 0) return weapon;
        }
        return weights.Keys.LastOrDefault();
    }

    // (primary, secondary) designer names without the weapon_ prefix; null when the team has no table (spectators)
    public (string Primary, string Secondary)? Pick(string map, int team)
    {
        string? primary = Draw(Expected(map, team, "primary"));
        string? secondary = Draw(Expected(map, team, "secondary"));
        if (primary == null || secondary == null) return null;
        Given++;
        givenCounts[primary] = givenCounts.GetValueOrDefault(primary) + 1;
        givenCounts[secondary] = givenCounts.GetValueOrDefault(secondary) + 1;
        return (primary, secondary);
    }

    // given share vs the pros' share (averaged over both sides of the map) for telemetry
    public string Describe(string map)
    {
        var expected = new Dictionary<string, double>();
        foreach (int team in new[] { 2, 3 })
            foreach (string slot in new[] { "primary", "secondary" })
                foreach (var (weapon, weight) in Expected(map, team, slot)) expected[weapon] = expected.GetValueOrDefault(weapon) + weight / 2;
        return string.Join(",", expected.OrderByDescending(pair => pair.Value).Select(pair =>
            $"{pair.Key}:{(Given > 0 ? 100.0 * givenCounts.GetValueOrDefault(pair.Key) / Given : 0):F0}/{100 * pair.Value:F0}%"));
    }
}
