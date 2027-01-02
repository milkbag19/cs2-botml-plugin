# MilkNet: learned bots for CS2 deathmatch

MilkNet is the game-server side of milknet. It was called BotMl up to 0.5.0 (the `BotMl/` folder of older commits); 0.6.0 renamed the plugin, its `botml_*` console variables and commands to `milknet_*`, `botml_server.cfg` to `milknet_server.cfg`, and the `[AI]` name tag to `[milknet]`.

MilkNet is a [CounterStrikeSharp](https://github.com/roflmuffin/CounterStrikeSharp) plugin that lets a learned policy drive Counter-Strike 2 bots on a dedicated server. The policy is a small recurrent network trained by behavioural cloning on public pro demos. The plugin runs it once per server tick for all learned bots through ONNX Runtime.

It is experimental. The learned bots move and fight, but they are still weaker than Valve's expert bots.

## How it works

- Each tick the plugin snapshots the players, extracts the policy's input features with engine traces, makes one batched ONNX call for all learned bots, and samples an action per bot: view angles, movement keys and buttons.
- The actions go to the game through [XBribo/CS2-Bot-Controller](https://github.com/XBribo/CS2-Bot-Controller) (AGPL-3.0). MilkNet compiles against its `BotControllerApi` capability contract and needs it at runtime. Credit for the bot control layer goes to that project.
- One model serves four tiers: `pro`, `25k`, `20k` and `avg`. The lower tiers are the same model with added reaction delay, aim noise and sampling temperature.
- Each learned bot's name carries an `[milknet]` tag and its tier, for example `[milknet] Pro Rock` or `[milknet] Avg Shark`. Bots the policy is not driving keep their stock names, or show `[milknet] Stock <name>` with `milknet_prefix_native 1`.
- The plugin fails closed. A learned bot goes back to the stock bot AI when any of these happens:
  - the per-tick cost stays above 2 ms for 64 ticks in a row;
  - the bot gets no applied action for 128 ticks;
  - the tick throws (three exceptions switch learned control off until `milknet_ml_reload`);
  - the model, spec or tier files fail to load or fail their checks;
  - BotController's control path does not respond.

## What is not in this repository

The model weights (`policy_v2.onnx`), the tier table (`tiers_v2.json`), the angle bins (`bins_v2.json`) and the feature spec (`features_v1.json`) are not included, and neither are the training code or any data. Without those files in `plugins/MilkNet/data/`, the plugin loads, logs why, and leaves every bot on stock AI. Comments in the source sometimes refer to design documents of the research project; those documents are not part of this repository.

## Requirements

- CS2 dedicated server with Metamod:Source 2.0 and CounterStrikeSharp 1.0.381 (API version 305 or later).
- CS2-Bot-Controller 0.10.3: the Metamod plugin, plus `BotControllerImpl` and the shared `BotControllerApi` assembly for CounterStrikeSharp.
- .NET 10 SDK to build.

## Build

1. Download the BotController 0.10.3 CSS API release zip from [CS2-Bot-Controller releases](https://github.com/XBribo/CS2-Bot-Controller/releases).
2. Copy `addons/counterstrikesharp/shared/BotControllerApi/BotControllerApi.dll` from that zip to `lib/BotControllerApi/BotControllerApi.dll`, or pass its path with `-p:BotControllerApiPath=...`.
3. Build:

   ```
   dotnet build MilkNet/MilkNet.csproj -c Release -o out
   ```

4. Copy `out/MilkNet.dll`, `MilkNet.deps.json`, `Microsoft.ML.OnnxRuntime.dll`, `libonnxruntime.so` and `libonnxruntime_providers_shared.so` to `game/csgo/addons/counterstrikesharp/plugins/MilkNet/`. Put the model and spec files in `plugins/MilkNet/data/`.

## Configuration

These are console variables. If `game/csgo/cfg/milknet_server.cfg` exists, the plugin runs it 1 s after every map start, and assigns tiers only after that.

| Cvar | Default | Meaning |
|---|---|---|
| `milknet_ml` | 1 | learned control on or off |
| `milknet_mix` | `pro:10,25k:15,20k:25,avg:50` | tier shares of the learned bots |
| `milknet_mix_counts` | empty | absolute counts `pro,25k,20k,avg`, overriding `milknet_mix` |
| `milknet_ml_quota` | -1 | how many bots are learned (-1 = all) |
| `milknet_prefix` | 1 | `[milknet] <tier>` name tag |
| `milknet_infer_async` | 0 | run inference on a worker thread, one tick behind |
| `milknet_degrade` | 1 | the 2 ms safety rule |
| `milknet_autodifficulty_fix` | 1 | hold `bot_autodifficulty_threshold_high/low` at 20/-20 so the engine does not re-rate bots |
| `milknet_prefix_native` | 0 | tag bots the policy is not driving as `[milknet] Stock` |
| `milknet_hold_bot_quota` | 0 | re-assert this `bot_quota` every 10 s if something changed it |
| `milknet_no_hibernate` | 0 | keep `sv_hibernate_when_empty` at 0 |
| `milknet_welcome` | a line linking this repository | chat line shown to players on join and every `milknet_welcome_interval` seconds |

`milknet_status` prints the plugin state and `milknet_bots` lists every bot with its driver, speed and position. The state is also written to `plugins/MilkNet/milknet_status.json` every 5 s.

## Licence

MilkNet is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`), because it links against CS2-Bot-Controller's AGPL-3.0 API. If you run a modified version on a server that other people play on, you must offer them its source. The default welcome line does that for this repository.
