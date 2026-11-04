"""Ordinary Python state, with no script objects or executable metadata."""
from dataclasses import dataclass, field, replace
from enum import Enum


@dataclass(frozen=True)
class Action:
    kind: str
    index: int = 0
    target: int = 0


def actions():
    return tuple([Action(k) for k in ('end_turn', 'refresh', 'upgrade_tavern', 'freeze')]
                 + [Action(k, i) for k in ('buy', 'reserve') for i in range(1, 9)]
                 + [Action(k, i) for k in ('sell', 'upgrade_card', 'position') for i in range(1, 8)]
                 + [Action(k, i) for k in ('play', 'sell_reserve') for i in range(1, 7)]
                 + [Action('choose', i) for i in range(1, 33)] + [Action('choice_button')]
                 + [Action('hero_skill')]
                 + [Action('choice_button', 2)])


class InvalidAction(ValueError):
    pass


class UnsupportedRule(RuntimeError):
    """Reject unrecognized rules explicitly; never drop effects or call an oracle."""
    def __init__(self, operation, template_id=None):
        self.operation, self.template_id = operation, template_id
        super().__init__('Handwritten rule pending: {}{}'.format(
            operation, '' if template_id is None else ' (template {})'.format(template_id)))


@dataclass
class Unit:
    type: str
    phantom: bool = False


@dataclass(frozen=True)
class CardRules:
    template: int
    variant: tuple = ()


@dataclass
class Card:
    template_id: int
    name: str
    tier: int
    race: int
    identity: int
    subtype: int
    units: list
    upgrades: list
    effect_text: str  # Observation/display only; never used to execute effects.
    location: int = 0
    instance_id: int = 0
    gold: bool = False
    sale_protected: bool = False
    evolved3: bool = False
    unit_type3: bool = False
    units2: bool = False
    custom: list = field(default_factory=lambda: [0] * 21)
    custom2: int = 0
    custom3: int = 0
    custom4: int = 0
    custom5: int = 0
    custom6: int = 0
    behavior: str = 'template'
    artanis_guard: bool = False
    dark_container: bool = False
    war_pig_warps: int = 0
    rules: tuple = ()

    @classmethod
    def from_template(cls, template, slot=0):
        data = template.data
        units = data['lv_unitType']['values']
        phantoms = data['lv_unitType2']['values']
        upgrades = data['lv_effect']['values']
        card = cls(template.id, template.name, template.tier, template.race,
                   template.identity, template.subtype,
                   [Unit(units[str(i)], phantoms.get(str(i), False)) for i in range(1, data['lv_units'] + 1)],
                   [upgrades[str(i)] for i in range(1, data['lv_effects'] + 1)],
                   data['lv_specialString'], location=slot,
                   unit_type3=data['lv_unitType3'], units2=data['lv_units2'])
        card.rules = (CardRules(template.id),)
        if slot:
            card.custom4 = 1
            card.gold = template.identity == 8
        else:
            card.gold = data['lv_evolved']
            card.sale_protected = data['lv_evolved2']
            card.evolved3 = data['lv_evolved3']
            card.custom = [data['lv_customValue1']['values'].get(str(i), 0) for i in range(21)]
            for i in range(2, 7):
                setattr(card, 'custom' + str(i), data['lv_customValue' + str(i)])
        return card

    def power(self, rules, attribute_upgrades, sacrifice=0, *, unit_values=None):
        # Game mechanics use original resource values; scoring passes its
        # episode's effective reward values explicitly.
        values = rules.economic_unit_values if unit_values is None else unit_values
        value = sum(values[unit.type] if unit.type is not None else 0 for unit in self.units if not unit.phantom) + int(sacrifice)
        count = sum(upgrade in attribute_upgrades for upgrade in self.upgrades)
        return value * (1 + .1 * count)

    def scalars(self):
        return [self.instance_id, self.location, self.template_id, self.race, self.tier,
                len(self.upgrades), len(self.units), self.identity, self.subtype,
                self.gold, self.sale_protected, self.evolved3, self.unit_type3,
                self.custom2, self.custom3, self.custom4, self.custom5, self.custom6, self.units2]


@dataclass
class GameState:
    seed: int
    packs: tuple
    player: dict
    positions: dict
    round: int = 1
    temporary_units: list = field(default_factory=list)
    phase: str = 'shop'
    steps: int = 0
    done: bool = False
    shop: list = field(default_factory=lambda: [0] * 15)
    shop_ids: list = field(default_factory=lambda: [0] * 15)
    next_shop_id: int = 0
    next_board_id: int = 0
    board: list = field(default_factory=lambda: [None] * 8)
    # Removed slots retain data for callbacks that were created before removal.
    retired_cards: dict = field(default_factory=dict)
    round_scores: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    operations: dict = field(default_factory=lambda: {'refresh': 0, 'enter': 0, 'sell': 0, 'triple': 0})
    previous_operations: dict = field(default_factory=lambda: {'refresh': 0, 'enter': 0, 'sell': 0, 'triple': 0})
    selection_slots: tuple = ()
    target_slots: tuple = ()
    choices: list = field(default_factory=list)
    last_choice_id: int = 0
    choice_trigger: dict = field(default_factory=dict)
    round_start_rewards: list = field(default_factory=list)
    round_end_rewards: list = field(default_factory=list)
    triple_draw_index: int = 3
    upgrade_counts: list = field(default_factory=lambda: [0] * 101)
    selection: object = None
    target: object = None
    target_queue: list = field(default_factory=list)
    random_candidates: list = field(default_factory=list)
    testing_units: list = field(default_factory=list)
    narud_destroyed: set = field(default_factory=set)
    greedy_serial: int = 0
    war_brothers: list = field(default_factory=lambda: [False, False])
    mobilized_units: list = field(default_factory=list)
    nagito_first: int = 0
    choice_memory: dict = field(default_factory=dict)
    highest_hatched: object = None
    reward_indices: list = field(default_factory=lambda: list(range(1, 2001)))
    greedy_data: dict = field(default_factory=dict)
    hero: str = ""
    hero_state: dict = field(default_factory=dict)
    hero_purchased: set = field(default_factory=set)
    hero_units: list = field(default_factory=list)
    hero_stock: list = field(default_factory=list)
    hero_catalog: list = field(default_factory=list)
    hero_offers: list = field(default_factory=list)
    conditional_discover_count: int = 0
    conditional_discover_templates: list = field(default_factory=lambda: [0] * 5)


@dataclass(frozen=True)
class PendingReward:
    kind: str
    payload: int
    index: int
    origin: int = 0


@dataclass
class CardChoice:
    id: int
    round: int
    templates: tuple
    title_key: str = ''
    linked: int = 0
    linked2: int = 0
    selected: int = 0
    return_unselected: bool = True
    options: tuple = ()
    footer: str = ''
    callback: str = ''
    footer2: str = ''
    purpose: str = ''
    role_index: int = 0
    role_template: int = 0
    row_memory: tuple = ()

    @property
    def visible(self):
        return bool(self.rows or self.footer or self.footer2)

    @property
    def rows(self):
        # New typed hero menus own their target metadata. Legacy GUI rows
        # deliberately retain stale affected/boolean cells below.
        from .heroes_sixth import PURPOSES
        if self.purpose in PURPOSES:
            return self.options
        options = self.options or tuple(ChoiceOption(1, value, affected=1) for value in self.templates)
        result = []
        for index, option in enumerate(options):
            previous = self.row_memory[index] if index < len(self.row_memory) else ChoiceOption(0, 0, accepts_mouse=False)
            # These source setters deliberately retain fields in recycled rows.
            if option.kind == 1:
                option = replace(option, boolean=previous.boolean)
            elif option.kind == 2:
                option = replace(option, affected=previous.affected)
            elif option.kind == 0:
                option = replace(option, affected=previous.affected, boolean=previous.boolean)
            result.append(option)
        return tuple(result)


@dataclass(frozen=True)
class ChoiceOption:
    kind: int
    value: int
    affected: int = 0
    boolean: bool = False
    accepts_mouse: bool = True
    value_string: str = ''
    title: str = ''
    text: str = ''


class TargetKind(Enum):
    CHANGE_RACE = 'change_race'
    ADD_PYLONS = 'add_pylons'
    REMOVE_UPGRADE = 'remove_upgrade'
    SWAP_ON_SALE = 'swap_on_sale'
    SPREAD_SHADOW = 'spread_shadow'
    NARUD = 'narud'
    SHADOW_FUSION = 'shadow_fusion'
    MOBILIZE_MINER = 'mobilize_miner'
    MOBILIZE_TRANSFER = 'mobilize_transfer'
    NAGITO_FIRST = 'nagito_first'
    NAGITO_SECOND = 'nagito_second'
    HATCHERY_SALE = 'hatchery_sale'


@dataclass(frozen=True)
class TargetRequest:
    origin: int
    kind: TargetKind
    trigger_name: str  # Observation metadata only; never dispatched as code.
    gold: bool = False


@dataclass(frozen=True)
class PositionSelection:
    buttons: tuple
    purpose: str = 'none'
    template: int = 0
    shop_slot: int = -1


@dataclass(frozen=True)
class Snapshot:
    format_version: int
    rule_fingerprint: str
    configuration: tuple
    state: GameState
    pool: object
    rng: tuple
