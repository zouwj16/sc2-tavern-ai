# Rule data

The environment uses two kinds of map-derived data.

| Location | Distributed | Needed for |
| --- | --- | --- |
| `sc2shop/native/data/*.json` | **yes** | everything: the Python rules, the CUDA environment, training, evaluation |
| `sc2shop/rules/` (rule bundle) | **no** | regenerating `native/data`, the Galaxy interpreter (`sc2shop/env.py`), integration tests, map export |

`sc2shop/native/data` holds static tables (card and unit stats, prices, upgrade
and pack contents, generated-card text) exported once from map version 1.3.5.16.
Their `.sha256` files are checked when the rules load, so `.gitattributes`
excludes the directory from line-ending conversion; do not edit these files by hand.

The rule bundle is the map's own script, XML and text plus official StarCraft II
catalogs. It is not distributed; you can build it from your own copy of the map
and game. Never commit or redistribute it (`sc2shop/rules/` is in `.gitignore`).
See [NOTICE.md](../NOTICE.md).

## Building the rule bundle

Requirements:

- your own copy of SC2 Tavern **v1.3.5.16** (the supported version);
- a local StarCraft II installation and the CascLib library, to export the
  official catalogs;
- `python -m pip install -e ".[extract]"`;
- a Git checkout of this repository (`export_native_inventory.py` records its
  commit).

### 1. Extract the map

```bash
python scripts/data/extract_map.py "path/to/星际酒馆v1.3.5.16.SC2Map" --output build/runtime/extracted
```

Images in the archive may report `Unsupported compression type`; the
environment does not read them.

### 2. Export official dependencies

```bash
python scripts/data/import_dependencies.py --game "path/to/StarCraft II" \
    --dll path/to/libCascLib.dll --output build/runtime/dependencies/official
```

The map also declares an achievement dependency; prepare it from your own mods
under `build/runtime/dependencies/`.

### 3. Index and assemble the bundle

```bash
SC2SHOP_DATA_ROOT=build/runtime python scripts/data/index_logic.py
python scripts/data/build_runtime_rules.py --source build/runtime --output sc2shop/rules
python scripts/validation/check_runtime_rules.py --root sc2shop/rules
python scripts/check_installation.py --require-data
```

`build_runtime_rules.py` refuses to overwrite an existing bundle.
`python -m sc2shop.rules_build --map <map>` checks a map against the supported
hashes in `configs/rules/supported_maps.json` and prints its build plan.

Instead of `sc2shop/rules/`, any directory can be used by setting
`SC2SHOP_DATA_ROOT`.

## Regenerating `native/data`

Only needed when you change how data is exported. Run in this order; later steps
read earlier outputs:

```bash
python scripts/data/export_native_inventory.py --output sc2shop/native/data/rules-v1.json --overwrite
python scripts/data/export_native_economy_data.py --output sc2shop/native/data/economy-v1.json
python scripts/data/export_native_generated_metadata.py
python scripts/data/export_hero_combat_metadata.py
python scripts/data/export_unit_races.py
python scripts/data/export_hero24_metadata.py
python scripts/data/export_shield_melee_metadata.py
```

Each step rewrites the matching `.sha256`. Compare with `git diff
sc2shop/native/data/*.sha256`: five files must match exactly; `rules-v1` and
`economy-v1` differ only in recorded provenance (the source commit and the hash
of `rules-v1.json`).

## Integration tests

With the bundle in place, the integration tests compare the hand-written rules
with the map script:

```bash
python -m pytest tests/integration
```

Without it they are skipped, as are the unit tests marked as needing the bundle.
