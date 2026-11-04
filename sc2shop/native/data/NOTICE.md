# Static rule metadata

`rules-v1.json` contains static card, unit, upgrade, pack and observation
metadata. `economy-v1.json` contains unit valuation and classification data;
`generated-v1.json` contains names, display text and attributes for generated
cards and variants. These were exported offline from the version-locked sources
described in the repository `NOTICE.md` and `docs/RULE_DATA.md`; their checksums are included alongside
the files. Effect strings are provenance and display data, never executable
rules. The files contain no generated Python implementations, Galaxy AST,
bytecode, training trajectories or model checkpoints. All economic behavior
is handwritten in `sc2shop/native/*.py`.

The repository's MIT license covers its original handwritten Python code; it
does not relicense the derived map/game metadata. Ownership remains with the
respective map and game authors, as with the map itself.
