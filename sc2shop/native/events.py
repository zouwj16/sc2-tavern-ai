"""Synchronous typed events invoking handwritten Python card functions.

Dispatch visits live slots in ascending order. A nested event completes before
the outer listener resumes; this is deliberately not a breadth-first queue.
"""
from dataclasses import dataclass
from enum import Enum, auto

from .state import UnsupportedRule, Unit


class EventKind(Enum):
    ENTER_PRE = auto()
    ENTER_POST = auto()
    SELF_ENTER = auto()
    ROUND_START = auto()
    ROUND_END = auto()
    REFRESH_PRE = auto()
    REFRESH_POST = auto()
    TAVERN_UPGRADE = auto()
    SELL_PRE = auto()
    SELL_POST = auto()
    MISSION_SELF = auto()
    MISSION_ANY = auto()
    MISSION_AFTER = auto()
    SELF_UPGRADE = auto()
    SELF_SELL_PRE = auto()
    SELF_SELL_POST = auto()
    DARK_SELF = auto()
    DARK_ANY = auto()
    SPAWN_SELF = auto()
    SPAWN_ANY = auto()
    HATCH_SELF = auto()
    HATCH_ANY = auto()
    WARP_SELF = auto()
    WARP_ANY = auto()
    ADDON_ANY = auto()
    ADDON_SELF = auto()
    RAPID_SELF = auto()
    RAPID_ANY = auto()
    GAIN_SHADOW_SELF = auto()
    GAIN_SHADOW_ANY = auto()
    LOSE_SHADOW_SELF = auto()
    TAKEN_SELF = auto()
    TAKEN_ANY = auto()
    TRIPLE_ANY = auto()
    PYLON_SELF = auto()
    PYLON_ANY = auto()
    VOID_PYLON_ANY = auto()
    MASS_SELF = auto()
    MASS_ANY = auto()


@dataclass(frozen=True)
class Event:
    kind: EventKind
    subject: int = 0
    card: object = None


def reaper_train(env, slot, event):
    """Template 1: one mineral after progress reaches 2, gold grants 2.

    Its own entry advances progress to 1. Progress is not reset after payout.
    Generic mission notifications retain the own/any/after ordering.
    """
    card = env.state.board[slot]
    if event.kind is EventKind.ENTER_PRE:
        card.custom[7] += 1
        if card.custom[7] == 2:
            env.events.emit(Event(EventKind.MISSION_SELF, slot), slots=(slot,))
            env.events.emit(Event(EventKind.MISSION_ANY, slot))
            env.events.emit(Event(EventKind.MISSION_AFTER, slot), slots=(slot,))
    elif event.kind is EventKind.MISSION_SELF and card.custom[7] == 2:
        from .mechanics import golden
        env.state.player['gv_玩家的晶体矿数'] += 2 if golden(card) else 1


def swarm_vanguard(env, slot, event):
    """Template 23: group (1) grants two Zerglings at round end, four gold."""
    if event.kind is EventKind.ROUND_END:
        if any(card and card.race == 1 for card in env.state.board):
            card = env.state.board[slot]
            from .mechanics import award, golden
            award(env, (slot,), (('Zergling', 4 if golden(card) else 2),))


def scrap_hunter(env, slot, event):
    # The aura suppresses ordinary sale income and other sale listeners in the
    # sale operation. Its own sale reward is resolved there after pool return.
    pass


def shadow_infestation(env, slot, event):
    if event.kind is EventKind.SELF_ENTER:
        from .state import TargetKind, TargetRequest
        env._start_target(TargetRequest(slot, TargetKind.CHANGE_RACE,
                                        'gt_E5BA94E794A8E69588E69E9CE69A97E5BDB1E4BEB5E89A80_Func'))


HANDLERS = {1: reaper_train, 23: swarm_vanguard, 67: scrap_hunter, 109: shadow_infestation}


def grant_units(env, slot, unit_type, count, phantom=False):
    # Keep empty_unit_grant_v1: empty strings do not become zero-cost units.
    if unit_type is None or unit_type == '' or count == 0:
        return 0
    env.rules.units[unit_type]  # Unknown static metadata is an explicit failure.
    card = env.state.board[slot]
    if card is None:
        raise ValueError('Cannot grant units to an empty slot')
    if count < -1:
        return 0  # The ordinary source loop executes zero iterations.
    count = 200 - len(card.units) if count == -1 else min(count, 200 - len(card.units))
    for _ in range(max(0, count)):
        card.units.append(Unit(unit_type, bool(phantom)))
    if count > 0:
        env.state.player['gv_刚才卡牌单位变更_ui用'] = True
        from .upgrades import sacrifice
        if 1 in card.upgrades:
            sacrifice(env, slot)
        if unit_type in ('Pylon', 'VoidPylon'):
            positions = env.state.positions
            any_pylon = not positions['gv_StopAnyPylonEffect'][slot]
            void_pylon = any_pylon and unit_type == 'VoidPylon' and not positions['gv_StopVoidPylonEffect'][slot]
            if any_pylon:
                positions['gv_StopAnyPylonEffect'][slot] = True
                if void_pylon:
                    positions['gv_StopVoidPylonEffect'][slot] = True
                env.events.emit(Event(EventKind.PYLON_SELF, slot), slots=(slot,))
                env.events.emit(Event(EventKind.PYLON_ANY, slot))
            if void_pylon:
                env.events.emit(Event(EventKind.VOID_PYLON_ANY, slot))
    return max(0, count)


class EventDispatcher:
    def __init__(self, env):
        self.env = env
        self.stack = []
        self.active_role = None
        self.active_role_index = 0

    def ensure_supported(self, template_id=None):
        if (any(reward.kind != 'greedy' for reward in self.env.state.round_end_rewards)
                or any(reward.kind not in ('dehaka_discover', 'greedy') for reward in self.env.state.round_start_rewards)):
            raise UnsupportedRule('unknown scheduled round reward')
        if template_id is not None and template_id not in HANDLERS:
            raise UnsupportedRule('card effects', template_id)
        for card in self.env.state.board:
            if card and (card.behavior not in ('template', 'miner', 'egg', 'inert', 'queen', 'infected', 'factory', 'outlaw')
                         or card.behavior == 'template' and any(role.template not in HANDLERS for role in card.rules)):
                raise UnsupportedRule('card/upgrade event dispatch', card.template_id)

    def emit(self, event, slots=range(1, 8)):
        self.stack.append(event)
        try:
            with self.env.auxiliary_state():
                self._visit(event, slots)
        finally:
            self.stack.pop()

    def _visit(self, event, slots):
        for slot in slots:
            card = event.card if event.kind in (EventKind.SELF_SELL_PRE, EventKind.SELF_SELL_POST) else self.env.state.board[slot]
            if card is not None and card.template_id != 0:
                if event.kind is EventKind.ROUND_END and card.unit_type3:
                    from .mechanics import projection_round
                    projection_round(self.env, slot)
                if card.behavior in ('inert', 'queen'):
                    pass
                elif card.behavior == 'miner':
                    if event.kind is EventKind.ROUND_START:
                        self.env.change_minerals(1)
                elif card.behavior == 'egg':
                    if event.kind is EventKind.ROUND_START:
                        from .mechanics import hatch_egg
                        hatch_egg(self.env, slot)
                elif card.behavior in ('infected', 'factory'):
                    from .heroes_fourth import custom_event
                    custom_event(self.env, slot, event)
                elif card.behavior == 'outlaw':
                    from .heroes_sixth import outlaw_event
                    outlaw_event(self.env, slot, event)
                else:
                    previous_role, previous_index = self.active_role, self.active_role_index
                    try:
                        for index, role in enumerate(card.rules):
                            self.active_role, self.active_role_index = role, index
                            try:
                                handler = HANDLERS[role.template]
                            except KeyError:
                                raise UnsupportedRule('card effects', role.template) from None
                            handler(self.env, slot, event)
                            # Source dispatch reads the current card's effect
                            # text between roles. Removing or replacing a live
                            # card clears the remaining callbacks. Own-sale
                            # callbacks deliberately use the saved sold card.
                            if (card.behavior != 'template' or
                                    event.kind not in (EventKind.SELF_SELL_PRE, EventKind.SELF_SELL_POST)
                                    and self.env.state.board[slot] is not card):
                                break
                    finally:
                        self.active_role, self.active_role_index = previous_role, previous_index
                if event.kind is EventKind.ROUND_END and self.env.state.board[slot]:
                    if self.env.state.board[slot].artanis_guard:
                        grant_units(self.env, slot, 'ZealotAiur2', 2)
                    from .mechanics import warp
                    for _ in range(self.env.state.board[slot].war_pig_warps):
                        warp(self.env, (('WarPig', 1),))
            if event.kind is EventKind.ROUND_END:
                from .production import round_production
                round_production(self.env, slot)


from .cards import HANDWRITTEN
HANDLERS.update(HANDWRITTEN)
from .terran import HANDWRITTEN as TERRAN
HANDLERS.update(TERRAN)
from .zerg import HANDWRITTEN as ZERG
HANDLERS.update(ZERG)
from .dark import HANDWRITTEN as DARK
HANDLERS.update(DARK)
from .protoss import HANDWRITTEN as PROTOSS
HANDLERS.update(PROTOSS)
from .primal import HANDWRITTEN as PRIMAL
HANDLERS.update(PRIMAL)
from .special import HANDWRITTEN as SPECIAL
HANDLERS.update(SPECIAL)
from .champions import HANDWRITTEN as CHAMPIONS
HANDLERS.update(CHAMPIONS)
from .targets import HANDWRITTEN as TARGETS
HANDLERS.update(TARGETS)
from .choices import HANDWRITTEN as CHOICES
HANDLERS.update(CHOICES)
