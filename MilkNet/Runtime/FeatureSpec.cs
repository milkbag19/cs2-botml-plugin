using System.Text.Json;

namespace MilkNet.Runtime;

// Constants and tables of feature spec v1 (docs/FEATURE-SPEC.md). The weapon table and the feature names are
// loaded from spec/features_v1.json and checked against the constants compiled in here; any mismatch fails closed.
public sealed class FeatureSpec
{
    public const int SpecVersion = 1;
    public const int FeatureCount = 87;
    public const int EnemySlots = 3;
    public const int OwnBlockSize = 29;
    public const int EnemyBlockSize = 14;
    public const int RayBlockStart = OwnBlockSize + EnemySlots * EnemyBlockSize; // 71
    public const int RayCount = 16;

    public const double EyeHeightStanding = 64.0;
    public const double EyeHeightDuckDrop = 18.0;
    public const double ChestBelowEye = 16.0;
    public const double KneeHeight = 18.0;
    public const double LosToleranceUnits = 1.0;
    public const double RayMaxDistance = 1024.0;
    public static readonly int[] RayYawOffsetsDegrees = { 0, 45, 90, 135, 180, 225, 270, 315 };

    public const double VelocityScale = 250.0;
    public const double PositionScale = 4096.0;
    public const double DistanceScale = 2048.0;
    public const double DistanceClip = 4.0;
    public const double ElevationScaleDegrees = 45.0;
    public const double ElevationClip = 2.0;
    public const double PitchScaleDegrees = 89.0;
    public const double HealthScale = 100.0;
    public const int RecoilCapShots = 30;
    public const int ShotCapTicks = 128;
    public const int VisibleCapTicks = 128;
    public const int DamageWindowTicks = 64;
    public const double DamageScale = 100.0;
    public const double HealthBucketSize = 25.0;
    public const double FovHalfHorizontalDegrees = 53.13;
    public const double FovHalfVerticalDegrees = 36.87;

    public static readonly string[] WeaponClasses = { "knife", "pistol", "smg", "rifle", "sniper", "shotgun", "machinegun", "other" };
    public const int WeaponClassOther = 7;
    public const int WeaponClassKnife = 0;

    public static readonly Dictionary<string, int> MapIds = new()
    {
        ["de_ancient"] = 0, ["de_anubis"] = 1, ["de_dust2"] = 2, ["de_inferno"] = 3, ["de_mirage"] = 4,
        ["de_nuke"] = 5, ["de_overpass"] = 6, ["de_train"] = 7, ["de_vertigo"] = 8,
    };
    public const int UnknownMapId = 255;

    // Enemy slot field offsets.
    public const int SlotPresent = 0, SlotBearingSin = 1, SlotBearingCos = 2, SlotElevationHead = 3, SlotElevationChest = 4,
        SlotDistance = 5, SlotRelVelForward = 6, SlotRelVelRight = 7, SlotRelVelUp = 8, SlotLosHead = 9, SlotLosChest = 10,
        SlotTimeVisible = 11, SlotHealthBucket = 12, SlotFacingCos = 13;

    public static readonly string[] FeatureNames = BuildFeatureNames();

    public static int FeatureIndex(string name) => Array.IndexOf(FeatureNames, name);

    private readonly Dictionary<int, (int ClassIndex, int MaxClip)> weaponTable = new();
    private int knifeSkinFirst = 500, knifeSkinLast = 599;

    private static string[] BuildFeatureNames()
    {
        var names = new List<string>
        {
            "own_vel_forward", "own_vel_right", "own_vel_up", "own_speed_2d", "own_pitch", "own_yaw_sin", "own_yaw_cos",
            "own_health", "own_armor", "own_has_helmet",
        };
        names.AddRange(WeaponClasses.Select(className => $"own_weapon_{className}"));
        names.AddRange(new[]
        {
            "own_clip_fraction", "own_duck_amount", "own_is_walking", "own_is_airborne", "own_is_scoped",
            "own_time_since_shot", "own_recoil_index", "own_damage_taken_1s", "own_pos_x", "own_pos_y", "own_pos_z",
        });
        string[] suffixes =
        {
            "present", "bearing_sin", "bearing_cos", "elevation_head", "elevation_chest", "distance",
            "rel_vel_forward", "rel_vel_right", "rel_vel_up", "los_head", "los_chest", "time_visible",
            "health_bucket", "facing_cos",
        };
        for (int slot = 0; slot < EnemySlots; slot++)
            names.AddRange(suffixes.Select(suffix => $"enemy{slot}_{suffix}"));
        names.AddRange(RayYawOffsetsDegrees.Select(offset => $"ray_eye_{offset:000}"));
        names.AddRange(RayYawOffsetsDegrees.Select(offset => $"ray_knee_{offset:000}"));
        return names.ToArray();
    }

    // Loads spec/features_v1.json and verifies it against this build. Throws InvalidDataException on any mismatch.
    public static FeatureSpec Load(string specPath)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(specPath));
        var root = document.RootElement;
        int specVersion = root.GetProperty("spec_version").GetInt32();
        int featureCount = root.GetProperty("feature_count").GetInt32();
        if (specVersion != SpecVersion || featureCount != FeatureCount)
            throw new InvalidDataException($"spec version/count mismatch: file v{specVersion}/{featureCount}, plugin v{SpecVersion}/{FeatureCount}");
        var fileNames = root.GetProperty("features").EnumerateArray().Select(entry => entry.GetProperty("name").GetString()).ToArray();
        if (!fileNames.SequenceEqual(FeatureNames))
            throw new InvalidDataException("feature names in spec file differ from the plugin's order");
        var classes = root.GetProperty("weapon_classes").EnumerateArray().Select(entry => entry.GetString()).ToArray();
        if (!classes.SequenceEqual(WeaponClasses))
            throw new InvalidDataException("weapon class order differs");
        var constants = root.GetProperty("constants");
        CheckConstant(constants, "eye_height_standing", EyeHeightStanding);
        CheckConstant(constants, "eye_height_duck_drop", EyeHeightDuckDrop);
        CheckConstant(constants, "chest_below_eye", ChestBelowEye);
        CheckConstant(constants, "knee_height", KneeHeight);
        CheckConstant(constants, "los_tolerance_units", LosToleranceUnits);
        CheckConstant(constants, "ray_max_distance", RayMaxDistance);
        CheckConstant(constants, "velocity_scale", VelocityScale);
        CheckConstant(constants, "position_scale", PositionScale);
        CheckConstant(constants, "distance_scale", DistanceScale);
        CheckConstant(constants, "distance_clip", DistanceClip);
        CheckConstant(constants, "elevation_scale_degrees", ElevationScaleDegrees);
        CheckConstant(constants, "elevation_clip", ElevationClip);
        CheckConstant(constants, "pitch_scale_degrees", PitchScaleDegrees);
        CheckConstant(constants, "health_scale", HealthScale);
        CheckConstant(constants, "recoil_cap_shots", RecoilCapShots);
        CheckConstant(constants, "shot_cap_ticks", ShotCapTicks);
        CheckConstant(constants, "visible_cap_ticks", VisibleCapTicks);
        CheckConstant(constants, "damage_window_ticks", DamageWindowTicks);
        CheckConstant(constants, "damage_scale", DamageScale);
        CheckConstant(constants, "health_bucket_size", HealthBucketSize);

        var spec = new FeatureSpec();
        foreach (var entry in root.GetProperty("weapon_table").EnumerateObject())
        {
            string className = entry.Value.GetProperty("class").GetString()!;
            int classIndex = Array.IndexOf(WeaponClasses, className);
            if (classIndex < 0) throw new InvalidDataException($"unknown weapon class {className}");
            spec.weaponTable[int.Parse(entry.Name)] = (classIndex, entry.Value.GetProperty("max_clip").GetInt32());
        }
        var knifeRange = root.GetProperty("knife_skin_index_range").EnumerateArray().Select(value => value.GetInt32()).ToArray();
        spec.knifeSkinFirst = knifeRange[0];
        spec.knifeSkinLast = knifeRange[1];
        foreach (var mapEntry in root.GetProperty("map_ids").EnumerateObject())
            if (!MapIds.TryGetValue(mapEntry.Name, out int mapId) || mapId != mapEntry.Value.GetInt32())
                throw new InvalidDataException($"map id mismatch for {mapEntry.Name}");
        return spec;
    }

    private static void CheckConstant(JsonElement constants, string name, double expected)
    {
        double fileValue = constants.GetProperty(name).GetDouble();
        if (Math.Abs(fileValue - expected) > 1e-12)
            throw new InvalidDataException($"constant {name}: file {fileValue}, plugin {expected}");
    }

    public int WeaponClassIndex(int itemDefinitionIndex)
    {
        if (itemDefinitionIndex < 0) return WeaponClassOther;
        if (itemDefinitionIndex >= knifeSkinFirst && itemDefinitionIndex <= knifeSkinLast) return WeaponClassKnife;
        return weaponTable.TryGetValue(itemDefinitionIndex, out var entry) ? entry.ClassIndex : WeaponClassOther;
    }

    public int MaxClip(int itemDefinitionIndex) =>
        itemDefinitionIndex >= 0 && weaponTable.TryGetValue(itemDefinitionIndex, out var entry) ? entry.MaxClip : 0;

    public static int MapIdFor(string mapName) => MapIds.TryGetValue(mapName, out int mapId) ? mapId : UnknownMapId;
}
