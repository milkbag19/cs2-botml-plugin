using MilkNet.Runtime;

namespace MilkNet;

// Rig-only transition log for closed-loop training (PPO, learn/ppo.py). One binary file per server run under
// <plugin>/rollouts/. Each record is one learned-bot decision: the exact model inputs, the sampled action bins and
// the reward events since the previous decision; a terminal record (action -1) follows every death.
//   int32 magic 0x524C424D ("MBLR"), int32 version 2, int32 featureCount, then records:
//   int32 slot, int32 lifeSerial, int32 tick, float features[featureCount], float previousAction[17], float intent,
//   float anchorScale, int16 yawBin, int16 pitchBin, byte moveClass, byte buttonBits, byte intentNext, byte terminal,
//   float kills, float damageDealt, float damageTaken, int16 weaponId (version 2: the model's weapon_id input, WeaponVocabulary)
public sealed class RolloutRecorder : IDisposable
{
    private readonly BinaryWriter writer;
    public int FeatureCount { get; }
    public long Records { get; private set; }

    public RolloutRecorder(string directory, int featureCount, string modelName)
    {
        Directory.CreateDirectory(directory);
        FeatureCount = featureCount;
        string path = Path.Combine(directory, $"rollout-{DateTime.UtcNow:yyyyMMddTHHmmss}-{modelName}.bin");
        writer = new BinaryWriter(new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 20));
        writer.Write(0x524C424D);
        writer.Write(2);
        writer.Write(featureCount);
    }

    public void Write(int slot, int lifeSerial, int tick, ReadOnlySpan<float> features, ReadOnlySpan<float> previousAction, float intent,
                      float anchorScale, int yawBin, int pitchBin, int moveClass, int buttonBits, int intentNext, bool terminal,
                      float kills, float damageDealt, float damageTaken, long weaponId)
    {
        writer.Write(slot);
        writer.Write(lifeSerial);
        writer.Write(tick);
        for (int index = 0; index < FeatureCount; index++) writer.Write(index < features.Length ? features[index] : 0f);
        for (int index = 0; index < PolicyModel.PreviousActionSize; index++) writer.Write(index < previousAction.Length ? previousAction[index] : 0f);
        writer.Write(intent);
        writer.Write(anchorScale);
        writer.Write((short)yawBin);
        writer.Write((short)pitchBin);
        writer.Write((byte)moveClass);
        writer.Write((byte)buttonBits);
        writer.Write((byte)intentNext);
        writer.Write((byte)(terminal ? 1 : 0));
        writer.Write(kills);
        writer.Write(damageDealt);
        writer.Write(damageTaken);
        writer.Write((short)weaponId);
        Records++;
    }

    public void Dispose()
    {
        writer.Flush();
        writer.Dispose();
    }
}
