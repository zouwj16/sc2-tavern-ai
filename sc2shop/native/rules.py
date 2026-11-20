"""Versioned, immutable static metadata for handwritten rules."""
from dataclasses import dataclass
from functools import lru_cache, cached_property
import hashlib
import json
from pathlib import Path
import random
from types import MappingProxyType


MAP_VERSION = '1.3.5.16'
RULE_MANIFEST_SHA256 = 'b6938162ef769688d68e2f678d5db8ac40d7a63e95e32169b574174d3b5a2376'
MAP_RAW_SHA256 = '7b9c39e1cc7de7e0634c8223dda7ebaf724c5bddf11ce81bbaa66b91fcea5e64'
MAP_PROGRAM_SHA256 = 'cfb5a029cd4dc0dc67d25deaa8220562dffbe180a1c34048606c1ec73b48377f'
APPLIED_FIXES = ('warp_empty_receiver_v1', 'empty_unit_grant_v1',
                 'war_mobilization_custom_card_star_v1', 'empty_template_unit_draw_v1')
CATALOG_SHA256 = '26829f86cfa950c1ad7f6cdcbe4cbcbc248e92bfad5837829db647a3bfea5041'


def default_packs(seed):
    """The pack RNG is separate from the game's RNG, exactly as in training."""
    rng = random.Random(seed ^ 0x5041434b)
    return tuple([1, 2, 3, rng.choice([4, 5, 6])] + sorted(rng.sample(range(7, 13), 2)))


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class Template:
    id: int
    name: str
    tier: int
    race: int
    identity: int
    subtype: int
    pack: int
    tags: frozenset
    data: object
    metadata: object


@dataclass(frozen=True)
class Rules:
    fingerprint: str
    templates: object
    packs: object
    units: object
    upgrades: object
    static_arrays: object
    schema: object
    observation_defaults: object
    economy: object
    generated: object

    @cached_property
    def economic_unit_values(self):
        return MappingProxyType({name: int(unit['minerals'] + unit['gas']) for name, unit in self.units.items()})

    @cached_property
    def reward_unit_values(self):
        """Defaults for effective reward tables, never a live scoring fallback."""
        values = dict(self.economic_unit_values)
        # Reward balancing is separate from resource values and observations.
        values.update(Battlecruiser=600, Battlecruiser2=600,
                      InfestedTerranCampaignElite=250,
                      VikingFighter=150, VikingAssault=150,
                      SiegeTank=375, SiegeTankSieged=375,
                      Goliath=250, Goliath2=250, WarPig=175,
                      MengskMarauder=350, TaurenSpaceMarine=600, RaynorCommando=1000,
                      Spectre=500, MutaliskViper=350, HotSNoxious=800, HotSNoxious2=800,
                      TempestPurifier=900, VoidRayShakuras=600, Archon3=700,
                      LurkerMP=500, LurkerMPBurrowed=500, Lurker=500, LurkerBurrowed=500, Viper=1000, Infestor=1000, Queen=100,
                      Liberator=400, LiberatorAG=400, DuskWing=500)
        return MappingProxyType(values)

    def unit_value(self, name):
        """Map resource value for production/selection mechanics, not scoring."""
        if name is None:
            return 0
        return self.economic_unit_values[name]  # Unknown units must never silently get zero value.

    @cached_property
    def unit_filters(self):
        from .unit_filters import UnitFilters
        return UnitFilters(self)

    @cached_property
    def nonstacking_upgrades(self):
        return frozenset(int(u) for u, definition in self.upgrades.items() if definition['lv_不可叠加'])


@lru_cache(maxsize=1)
def load_rules():
    path = Path(__file__).parent / 'data' / 'rules-v1.json'
    raw = path.read_bytes()
    expected = (path.parent / 'rules-v1.sha256').read_text(encoding='ascii').strip()
    fingerprint = hashlib.sha256(raw).hexdigest()
    if fingerprint != expected:
        raise ValueError('Native static data changed without a versioned export')
    data = json.loads(raw.decode('utf8'))
    supplemental = path.parent / 'economy-v1.json'
    supplemental_raw = supplemental.read_bytes()
    supplemental_hash = hashlib.sha256(supplemental_raw).hexdigest()
    if supplemental_hash != supplemental.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Native economy metadata fingerprint mismatch')
    economy = json.loads(supplemental_raw.decode('utf8'))
    if (economy['format_version'] != 1 or economy['manifest_sha256'] != RULE_MANIFEST_SHA256
            or economy['base_data_sha256'] != fingerprint):
        raise ValueError('Native economy metadata belongs to different rules')
    generated_path = path.parent / 'generated-v1.json'
    generated_raw = generated_path.read_bytes()
    if hashlib.sha256(generated_raw).hexdigest() != generated_path.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Native generated-card metadata fingerprint mismatch')
    generated = json.loads(generated_raw.decode('utf8'))
    if generated['format_version'] != 1 or generated['manifest_sha256'] != RULE_MANIFEST_SHA256:
        raise ValueError('Generated-card metadata belongs to different rules')
    fingerprint = hashlib.sha256(raw + supplemental_raw + generated_raw).hexdigest()
    for key, expected in (('rule_manifest_sha256', RULE_MANIFEST_SHA256),
                          ('map_raw_sha256', MAP_RAW_SHA256),
                          ('map_sha256', MAP_PROGRAM_SHA256),
                          ('catalog_sha256', CATALOG_SHA256)):
        if data[key] != expected:
            raise ValueError('Wrong rules version: ' + key)
    if data['format_version'] != 1:
        raise ValueError('Unknown native static data format')
    from .map_ai13 import apply, VERSION, MAP_SHA256
    apply(data, generated)
    fingerprint = hashlib.sha256((fingerprint + VERSION + MAP_SHA256).encode('ascii')).hexdigest()
    tags = data['static_arrays']['gv_cardTemplateTags']['values']
    templates = {}
    for entry in data['cards']:
        card = entry['card']
        index = entry['id']
        templates[index] = Template(
            index, card['lv_name'], card['lv_star'], card['lv_race'],
            card['lv_Identify'], card['lv_Identify2'],
            entry['metadata']['lv_卡牌所属拓展包'],
            frozenset(int(k) for k, v in tags.get(str(index), {}).get('values', {}).items() if v),
            _freeze(card), _freeze(entry['metadata']))
    if len(templates) != 178 or len({t.data['lv_specialString'] for t in templates.values()}) != 154:
        raise ValueError('Unexpected template/effect inventory')
    # Development-only action contract. Frozen releases retain their own loader.
    from .state import actions
    from dataclasses import asdict
    schema = data['schema']
    schema.update(actions=[asdict(a) for a in actions()], action_rules='sequential-hero-actions-v1')
    schema.pop('hash', None)
    schema['hash'] = hashlib.sha256(json.dumps(schema, sort_keys=True, ensure_ascii=False).encode('utf8')).hexdigest()
    from .hero_combat import metadata
    schema['hero_combat_metadata'] = hashlib.sha256(json.dumps(metadata(), sort_keys=True).encode('utf8')).hexdigest()
    schema['hash'] = hashlib.sha256(json.dumps({k:v for k,v in schema.items() if k != 'hash'}, sort_keys=True, ensure_ascii=False).encode('utf8')).hexdigest()
    fingerprint = hashlib.sha256((fingerprint + schema['hash']).encode('ascii')).hexdigest()
    return Rules(fingerprint, MappingProxyType(templates), _freeze(data['packs']),
                 _freeze(data['units']),
                 _freeze(data['static_arrays']['gv_所有卡牌升级']['values']),
                 _freeze(data['static_arrays']), _freeze(data['schema']),
                 _freeze(data['observation_defaults']), _freeze(economy), _freeze(generated))
