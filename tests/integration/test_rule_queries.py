"""Filter equivalence, phantom semantics and read-scoped scoring isolation."""
import unittest

from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Card, Unit


class RuleQueryTests(unittest.TestCase):
    def env(self, **kwargs):
        e = NativeTrainingEnv(observation_encoding='structured-v2', **kwargs)
        e.reset(17)
        return e

    def test_static_filters_match_every_original_catalog_predicate(self):
        from sc2shop.native.hero_combat import metadata
        e = self.env()
        filters = e.rules.unit_filters
        planes = metadata()['planes']
        for kind, row in e.rules.units.items():
            a, special = row['attributes'], e.rules.economy['units'][kind]['special']
            expected = dict(biological=a['Biological'], mechanical=a['Mechanical'], heroic=a['Heroic'],
                nonspecial=not special, biological_nonspecial=not special and a['Biological'],
                mechanical_nonspecial=not special and a['Mechanical'],
                nonhero_nonspecial=not special and not a['Heroic'],
                biological_nonhero_nonspecial=not special and a['Biological'] and not a['Heroic'],
                infestor_hatchable=a['Biological'] or a['Mechanical'] and not a['Heroic'],
                ground=planes[kind]['ground'], air=planes[kind]['air'],
                ground_nonspecial=not special and planes[kind]['ground'],
                air_only_nonhero_nonspecial=not special and not a['Heroic'] and planes[kind]['air'] and not planes[kind]['ground'])
            for key,value in expected.items():
                self.assertEqual(getattr(filters,key)[kind], bool(value), (kind,key))
        with self.assertRaises(TypeError): filters.nonspecial['Marine'] = False
        with self.assertRaises(KeyError): filters.nonspecial['not-a-catalog-unit']

    def test_selected_preserves_identity_duplicates_and_explicit_phantoms(self):
        from sc2shop.native.unit_filters import selected
        e = self.env()
        units = [Unit('Marine'),Unit('Marine',True),Unit('Reactor'),Unit('Marine')]
        selected_real = list(selected(units,e.rules.unit_filters.biological_nonspecial,include_phantoms=False))
        selected_all = list(selected(units,e.rules.unit_filters.biological_nonspecial,include_phantoms=True))
        self.assertEqual(selected_real,[units[0],units[3]])
        self.assertEqual(selected_all,[units[0],units[1],units[3]])
        self.assertIs(selected_all[1],units[1])

    def test_score_context_reuses_stats_only_within_one_read(self):
        from sc2shop.native.scoring import context_for, scoring_scope
        e = self.env(hero='狂热者')
        c = Card.from_template(e.rules.templates[2],1)
        c.units = [Unit('Marine')]; c.upgrades = [6]
        e.state.board[1] = c
        with scoring_scope(e) as context:
            first = e.card_power(c,11)
            self.assertIs(context,context_for(e))
            stats = context.card(c)
            self.assertIs(stats,context.card(c))
            self.assertEqual(set(stats.bases),{0,11})  # Zealot excludes resource sacrifice from its bonus.
        self.assertIsNone(e._score_context)
        import weakref
        previous = weakref.ref(context)
        del context
        self.assertIsNone(previous())  # No cycle retained by the card statistics.
        c.units += [Unit('Marine')]
        self.assertGreater(e.card_power(c,11),first)
        e.state.positions['gv_献祭生命值'][1] = 6000
        c.units = [Unit('KerriganChar')]
        before=e.power()
        e.state.positions['gv_献祭生命值'][1] = 6001
        self.assertGreater(e.power(),before)


if __name__ == '__main__': unittest.main()
