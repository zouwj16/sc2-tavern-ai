# Map deployment

The trained student runs inside StarCraft II: its forward pass is generated as
Galaxy script and its weights are stored in a data Mod, so the AI needs no
network connection, no external process and no API calls.

## How it works

- **Export** (`scripts/map_policy/entity/export.py`) – folds embedding lookups
  and fixed projections into tables (for example card embedding × first linear
  layer), drops the value head and quantizes everything to Q12 fixed point
  (value × 4096, stored as 16-bit integers).
- **Runtime** (`scripts/map_policy/entity/*.galaxy.in`, `scripts/map_policy/v4/`) –
  Galaxy implementation of the encoders, attention, readout and action heads
  (`forward`, `encoder`, `attention`, `heads`), plus the observation encoder
  written against the map's own state (`native_*`), the action driver and the
  difficulty sampler (`v4/difficulty_runtime.galaxy`).
- **Scheduling** – inference is split into slices that run within a per-frame
  compute budget (`--budget`, default 400,000), so the game does not stall.
- **Weights Mod** – `Base.SC2Data/GameData/SC2NNWeights.xml` stores the
  quantized weights as user data; the map loads them at start and verifies a
  checksum.

## Updating a released AI map

`scripts/release/entity_map.py` refreshes a map that already contains this
runtime (a released "AI" version of SC2 Tavern) with a new checkpoint and writes a
new map and weights Mod. It never modifies its inputs.

Requirements (Windows):

- Python environment from [TRAINING.md](TRAINING.md) (CPU PyTorch is enough);
- Node.js (MPQ archives are read and written by `tools/mpq/*.js`);
- PowerShell 7 (`pwsh`, used for an independent XML syntax check);
- the local rule bundle `sc2shop/rules/` built from your copy of the map
  ([RULE_DATA.md](RULE_DATA.md)); export reads its symbol index;
- the source AI map and its weights Mod.

```powershell
python scripts/release/entity_map.py `
  --source-map "path\to\星际酒馆v1.3.5.16+AI+14.SC2Map" `
  --source-mod "path\to\SC2NN-V1.1.SC2Mod" `
  --checkpoint models\student.pt `
  --difficulty-settings configs\deployment\difficulty_settings.json `
  --name "星际酒馆-my-ai.SC2Map" --mod-version 1.0 --mod-channel test `
  --output build\release-my-ai
```

The output directory contains the new `.SC2Map`, the `.SC2Mod`, text patches of
every edited file and `validation.json`. The script:

1. unpacks both archives into the output directory;
2. regenerates the network code, weight tables and hero/unit tables for the
   checkpoint, and (with `--difficulty-settings`) updates the five difficulty
   parameters in both the editor triggers and the generated script;
3. refuses any change outside the expected files and checks the trigger
   references it touched;
4. parses the edited XML;
5. packs both archives, unpacks them again and compares every file's SHA-256
   with the working directory.

`--mod-channel test` gives the Mod an independent name so it cannot replace a
published production Mod. With `--game "C:\Program Files (x86)\StarCraft II"`
the script also boots the map in an isolated client and waits for the AI runtime
to report ready.

## What is and is not verified

`validation.json` records what was checked: archive round trip, XML syntax,
changed files and trigger references. It records `editor_reload: false` and,
unless `--game` was given, `engine_boot_passed: false`. Open the map in the
StarCraft II Editor and play a game before publishing it; the static checks do not
replace either.

## Difficulty

The map offers five levels from the same network. Level 5 plays the argmax action.
Lower levels replace some development decisions (buy, hold, reroll, tier-up) from
round 3 with samples among near-best alternatives; selling, positioning, menus
and skills are never degraded. The parameters are in
`configs/deployment/difficulty_settings.json`; `scripts/evaluate.py difficulty`
measures their effect with the same sampler on the GPU
([RESULTS.md](RESULTS.md#difficulty-levels)).

![Difficulty levels](assets/difficulty.en.png)

The in-game sampler uses Galaxy fixed-point arithmetic and its own random stream
per player, so in-game results differ slightly from the GPU measurement.
