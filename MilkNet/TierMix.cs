namespace MilkNet;

// Target tier counts for the ML bots (PLAN §4): either percentages (milknet_mix "pro:10,25k:15,20k:25,avg:50") applied to
// the number of ML bots, or absolute counts (milknet_mix_counts "1,2,3,4"), which also fix the number of ML bots.
public static class TierMix
{
    public static readonly string[] TierOrder = { "pro", "25k", "20k", "avg" };
    public static readonly Dictionary<string, string> Prefixes = new()
    {
        ["pro"] = "[milknet] Pro ", ["25k"] = "[milknet] 25k ", ["20k"] = "[milknet] 20k ", ["avg"] = "[milknet] Avg ",
    };
    // Bots the learned policy is not driving (stock AI, or a learned bot handed back to stock AI).
    public const string NativePrefix = "[milknet] Stock ";
    public const string FallbackPrefix = "[milknet] Fallback ";   // a learned bot handed back to native AI (over budget, fault)
    // Tags written by earlier plugin versions (BotMl 0.5.x and older used "[AI]"), still stripped so a reload never stacks two tags.
    private static readonly string[] LegacyPrefixes =
    {
        "[PRO] ", "[25K] ", "[20K] ", "[AVG] ",
        "[AI] Pro ", "[AI] 25k ", "[AI] 20k ", "[AI] Avg ", "[AI] Stock ", "[AI] Fallback ",
    };

    public static bool TryParsePercentages(string text, out double[] shares, out string error)
    {
        shares = new double[TierOrder.Length];
        error = "";
        foreach (string part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var pieces = part.Split(':', StringSplitOptions.TrimEntries);
            int tierIndex = pieces.Length == 2 ? Array.IndexOf(TierOrder, pieces[0].ToLowerInvariant()) : -1;
            if (tierIndex < 0 || !double.TryParse(pieces[1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double share) || share < 0)
            {
                error = $"bad mix entry '{part}'";
                return false;
            }
            shares[tierIndex] = share;
        }
        if (shares.Sum() <= 0)
        {
            error = "mix shares sum to 0";
            return false;
        }
        return true;
    }

    public static bool TryParseCounts(string text, out int[] counts)
    {
        counts = new int[TierOrder.Length];
        var parts = text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (parts.Length != TierOrder.Length) return false;
        for (int index = 0; index < parts.Length; index++)
            if (!int.TryParse(parts[index], out counts[index]) || counts[index] < 0) return false;
        return true;
    }

    // Largest-remainder apportionment of botCount bots, with at least minimumPro pro bots once botCount >= 6.
    public static int[] Apportion(double[] shares, int botCount, int minimumPro)
    {
        var counts = new int[shares.Length];
        if (botCount <= 0) return counts;
        double total = shares.Sum();
        var remainders = new double[shares.Length];
        for (int index = 0; index < shares.Length; index++)
        {
            double exact = botCount * shares[index] / total;
            counts[index] = (int)Math.Floor(exact);
            remainders[index] = exact - counts[index];
        }
        int missing = botCount - counts.Sum();
        foreach (int index in Enumerable.Range(0, shares.Length).OrderByDescending(index => remainders[index]).ThenBy(index => index).Take(missing))
            counts[index]++;
        if (botCount >= 6 && counts[0] < minimumPro)
        {
            int needed = Math.Min(minimumPro, botCount) - counts[0];
            for (int taken = 0; taken < needed; taken++)
            {
                // Take from the tier with the most bots, weakest first on ties.
                int donor = Enumerable.Range(1, shares.Length - 1).OrderByDescending(index => counts[index]).ThenByDescending(index => index).First();
                if (counts[donor] == 0) break;
                counts[donor]--;
                counts[0]++;
            }
        }
        return counts;
    }

    // The tier with the largest deficit (target - current); ties go to the stronger tier. -1 when nothing is missing.
    public static int LargestDeficit(int[] targets, int[] current)
    {
        int bestIndex = -1, bestDeficit = 0;
        for (int index = 0; index < targets.Length; index++)
        {
            int deficit = targets[index] - current[index];
            if (deficit > bestDeficit)
            {
                bestDeficit = deficit;
                bestIndex = index;
            }
        }
        return bestIndex;
    }

    public static string StripPrefix(string name)
    {
        // model-tagged form: "[milknet v4] Pro Rock", "[milknet 2.2.12] Fallback Rock" (BotMl 0.3.3-0.5.x: "[AI v4] Pro Rock")
        var modelTag = System.Text.RegularExpressions.Regex.Match(name, @"^\[(milknet|AI) [^\]]+\] (Pro|25k|20k|Avg|Fallback) ");
        if (modelTag.Success) return name[modelTag.Length..];
        foreach (string prefix in Prefixes.Values.Append(NativePrefix).Append(FallbackPrefix).Concat(LegacyPrefixes))
            if (name.StartsWith(prefix, StringComparison.Ordinal)) return name[prefix.Length..];
        return name;
    }

    public static readonly Dictionary<string, string> TierLabels = new() { ["pro"] = "Pro", ["25k"] = "25k", ["20k"] = "20k", ["avg"] = "Avg" };
    public const int MaxNameBytes = 31;   // engine player-name limit is 32 bytes including the terminator

    // The tag a bot shows: learned "[milknet v4] Pro Rock" (or "[milknet] Pro Rock" without the model), degraded
    // "[milknet v4] Fallback Rock", stock "[milknet] Stock Rock". The player-style part is truncated to fit, never the tag.
    public static string FormatName(string baseName, string? tierName, string modelName, bool degraded, bool includeModel)
    {
        string tag = tierName == null ? NativePrefix
            : (includeModel ? $"[milknet {modelName}] " : "[milknet] ") + (degraded ? "Fallback " : TierLabels[tierName] + " ");
        string name = baseName;
        while (name.Length > 0 && System.Text.Encoding.UTF8.GetByteCount(tag + name) > MaxNameBytes) name = name[..^1];
        return tag + name.TrimEnd();
    }
}
