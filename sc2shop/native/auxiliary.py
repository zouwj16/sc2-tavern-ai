"""Auxiliary-card deployment applies to an existing card, never a new slot."""
from .events import Event, EventKind
from .mechanics import award
from .state import UnsupportedRule
from .upgrades import add


IMPLEMENTED = frozenset(range(154, 161))


def deploy(env, template, slot):
    with env.auxiliary_state():
        if template == 154:
            from .mechanics import change_units, spawn
            from .production import remove_unit
            card, count = env.state.board[slot], 0
            for index in range(len(card.units)):
                kind = card.units[index].type
                if count >= 5:
                    break
                if env.rules.unit_filters.biological_nonspecial[kind] and kind != 'InfestedTerranCampaign':
                    count += 1
                    change_units(env, slot, kind, 'InfestedTerranCampaign', phantoms=False)
            remove_unit(env, slot, 'InfestedTerranCampaign', count)
            if count:
                spawn(env, (('InfestedTerranCampaign', count),), origin=slot)
        elif template == 155:
            card = env.state.board[slot]
            if card.race != 2:
                card.war_pig_warps += 1
                card.effect_text += env.rules.generated['war_pig_warp_display']
        elif template == 156:
            add(env, slot, 2)
        elif template == 157:
            env.change_minerals(1)
            env.events.emit(Event(EventKind.SELF_ENTER, slot), slots=(slot,))
            from .mechanics import remove_card
            remove_card(env, slot)
        elif template == 158:
            if env.state.player['gv_玩家的酒馆等级'] >= 5:
                from .production import change_addon
                change_addon(env, slot, 'TechReactor')
        elif template == 159:
            award(env, (slot,), (('Spectre', 1),))
            card = env.state.board[slot]
            # Initialized mission definitions, retained as explicit game data.
            index, threshold = {1:(7,2), 3:(8,5), 9:(9,2), 10:(10,3), 21:(12,6),
                                94:(14,4)}.get(card.template_id, (0,0))
            if card.behavior=='outlaw':
                # Match this environment's outlaw_event stage-zero guard after
                # fusion. Never index a task at -1; the Spectre still arrives.
                stage=min(card.custom5,7)
                threshold=0
                if stage>=1:
                    index=stage-1
                    threshold=(4,2,4,6,4,6,4)[index]
            # Covert Ops completes unfinished tasks; it does not replay rewards.
            # Keep the Spectre grant above independent of task completion.
            if threshold and card.custom[index] < threshold:
                card.custom[index] = threshold
                repeat = 2 if index == 12 and card.gold and card.identity != 8 else 1
                for _ in range(repeat):
                    env.events.emit(Event(EventKind.MISSION_SELF, slot), slots=(slot,))
                    env.events.emit(Event(EventKind.MISSION_ANY, slot))
                for _ in range(repeat):
                    env.events.emit(Event(EventKind.MISSION_AFTER, slot), slots=(slot,))
        elif template == 160:
            award(env, (slot,), (('SCV', 1), ('Probe', 1), ('Drone', 1)))
            env.change_minerals(1)
        else:
            raise UnsupportedRule('auxiliary deployment', template)
