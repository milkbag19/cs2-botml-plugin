namespace MilkNet.Runtime;

// Exact weapon identity for the weapon embedding: the same list as pipeline/weapons.py WEAPON_VOCABULARY
// (spec/weapon_vocab.json; the golden test compares them). 0 = other/unknown, 1 = any knife, 2.. = the listed item defs.
public static class WeaponVocabulary
{
    public static readonly int[] ItemDefinitions = { 7, 16, 60, 9, 4, 61, 13, 1, 34, 30, 3, 17, 10, 36, 2, 40, 32, 8, 39, 63, 19, 33, 24, 23, 26, 64,
                                                     35, 25, 27, 29, 14, 28, 11, 38 };

    public static long Index(int itemDefinitionIndex)
    {
        if (itemDefinitionIndex == 42 || itemDefinitionIndex == 59 || (itemDefinitionIndex >= 500 && itemDefinitionIndex <= 599)) return 1;
        int position = Array.IndexOf(ItemDefinitions, itemDefinitionIndex);
        return position < 0 ? 0 : 2 + position;
    }
}
