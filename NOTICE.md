# Notice

This project is an independent, unofficial tool. It is not affiliated with or
endorsed by Blizzard Entertainment or the authors of the SC2 Tavern (星际酒馆时代服)
arcade map.

StarCraft II is a trademark of Blizzard Entertainment, Inc. The SC2 Tavern map,
its script, data, text and art belong to their respective authors.

What this repository contains:

- Original code, documentation and figures, licensed under the MIT license in
  `LICENSE`.
- `sc2shop/native/data/`: static numeric and text metadata (card, unit, upgrade
  and pack tables) derived offline from map version 1.3.5.16 so that the rule
  engine and the CUDA environment run without the map. The MIT license does not
  relicense this derived data; ownership remains with the map and game authors.
  See `sc2shop/native/data/NOTICE.md`.
- `models/`: trained network weights produced by this project (see
  `docs/MODEL_CARD.md`).

What it does not contain: the map file, its extracted script or XML, official
StarCraft II game data, or images taken from the game. You can build the local
rule bundle from your own copy of the map (`docs/RULE_DATA.md`); do not
redistribute what you build.
