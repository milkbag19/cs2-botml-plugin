using System.Text.Json;
using CounterStrikeSharp.API.Modules.Utils;

namespace MilkNet;

// Engine-vs-mesh LOS agreement (FEATURE-SPEC §3): traces every segment of spec/golden/trace_probes_<map>.json with the
// plugin's trace (SolidBrushOnly, no entity ignored) and compares with the offline mesh verdict.
public static class TraceProbes
{
    // mask "solidbrush" (the plugin's Masks.SolidBrushOnly = Solid|Window|PassBullets) or "solid" (Contents.Solid only).
    public static IEnumerable<string> Run(string probePath, string mapName, string maskName = "solidbrush")
    {
        if (!File.Exists(probePath))
        {
            yield return $"traceprobes map={mapName} missing {probePath}";
            yield break;
        }
        using var document = JsonDocument.Parse(File.ReadAllText(probePath));
        var root = document.RootElement;
        string probeMap = root.GetProperty("map").GetString() ?? "?";
        var options = new TraceOptions { InteractsWith = maskName == "solid" ? Contents.Solid : Masks.SolidBrushOnly };
        var start = new Vector(0f, 0f, 0f);
        var end = new Vector(0f, 0f, 0f);
        int total = 0, agree = 0, meshClear = 0, meshClearAgree = 0, meshBlocked = 0, meshBlockedAgree = 0, startSolid = 0;
        var mismatches = new List<string>();
        var hitDistanceErrors = new List<double>();
        foreach (var probe in root.GetProperty("probes").EnumerateArray())
        {
            var startValues = probe.GetProperty("start").EnumerateArray().Select(value => value.GetSingle()).ToArray();
            var endValues = probe.GetProperty("end").EnumerateArray().Select(value => value.GetSingle()).ToArray();
            start.X = startValues[0]; start.Y = startValues[1]; start.Z = startValues[2];
            end.X = endValues[0]; end.Y = endValues[1]; end.Z = endValues[2];
            double length = probe.GetProperty("length").GetDouble();
            bool expectedClear = probe.GetProperty("mesh_clear").GetBoolean();
            var result = Trace.TraceEndShape(start, end, null, options);
            if (result.IsAllSolid) startSolid++;
            double engineHitDistance = result.Fraction * length;
            bool engineClear = (1.0 - result.Fraction) * length <= 1.0;
            total++;
            if (engineClear == expectedClear) agree++;
            if (expectedClear) { meshClear++; if (engineClear) meshClearAgree++; }
            else
            {
                meshBlocked++;
                if (!engineClear)
                {
                    meshBlockedAgree++;
                    if (probe.TryGetProperty("mesh_hit_distance", out var meshHit) && meshHit.ValueKind == JsonValueKind.Number)
                        hitDistanceErrors.Add(Math.Abs(engineHitDistance - meshHit.GetDouble()));
                }
            }
            if (engineClear != expectedClear && mismatches.Count < 6)
                mismatches.Add($"[{string.Join(",", startValues.Select(value => value.ToString("F0")))}]->[{string.Join(",", endValues.Select(value => value.ToString("F0")))}] mesh_clear={expectedClear} engine_fraction={result.Fraction:F3}");
        }
        hitDistanceErrors.Sort();
        double medianHitError = hitDistanceErrors.Count > 0 ? hitDistanceErrors[hitDistanceErrors.Count / 2] : double.NaN;
        yield return $"traceprobes map={mapName} mask={maskName} probe_map={probeMap} probes={total} agreement_pct={100.0 * agree / Math.Max(1, total):F1} " +
                     $"mesh_clear={meshClear} engine_agrees_clear_pct={100.0 * meshClearAgree / Math.Max(1, meshClear):F1} " +
                     $"mesh_blocked={meshBlocked} engine_agrees_blocked_pct={100.0 * meshBlockedAgree / Math.Max(1, meshBlocked):F1} " +
                     $"blocked_hit_distance_median_abs_diff={medianHitError:F1} start_solid={startSolid} pass_95={(100.0 * agree / Math.Max(1, total) >= 95.0 ? "yes" : "no")}";
        foreach (string mismatch in mismatches) yield return $"traceprobes mismatch map={mapName} {mismatch}";
    }
}
