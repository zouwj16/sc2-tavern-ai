import unittest
from types import SimpleNamespace
from sc2shop.rl.card_power_shares import measure,statistics,PROTOCOL
from sc2shop.rl.dashboard_rankings import card_rankings,lineage_rankings
from sc2shop.rl.dashboard_history import compact_evaluation
from tests.unit.test_dashboard_rankings import point

def episode(parts):
    total=sum(parts.values())
    return dict(hero='A',rounds={'15':total},final_card_power=dict(protocol=PROTOCOL,total=total,powers=parts,
        shares={k:v/total for k,v in parts.items()} if total else None))

class Tests(unittest.TestCase):
    def test_attribution_uses_current_public_permanent_values(self):
        for live in (False,True):
            with self.subTest(live=live):
                env=SimpleNamespace(public_unit_values={'DarkTemplar':250 if live else 300},
                    power_unit_values={'DarkTemplar':999})
                expected=env.public_unit_values
                original=lambda card,sacrifice=0: sacrifice
                env.card_power=original
                def power(*,unit_values):
                    return env.card_power(SimpleNamespace(name='暗影卫队'),unit_values['DarkTemplar'])
                record=measure(env,power)
                self.assertIs(env.card_power,original)
                self.assertEqual(record['total'],expected['DarkTemplar'])
                self.assertEqual(record['powers'],{'暗影卫队':expected['DarkTemplar']})
                evaluation=dict(status='complete',episodes=[dict(hero='A',rounds={'15':expected['DarkTemplar']},final_card_power=record)])
                self.assertEqual(statistics(evaluation)['shares'],{'暗影卫队':1})

    def test_episode_normalization_missing_cards_and_zero_army(self):
        row=dict(status='complete',episodes=[episode({'甲':100}),episode({'乙':10000}),episode({})])
        stats=statistics(row)
        self.assertEqual(stats['shares'],{'甲':.5,'乙':.5})
        self.assertEqual(stats['zero_power_episodes'],1)
        self.assertEqual(compact_evaluation(dict(row,update=1,suite='full'))['card_power_statistics'],stats)
        row['episodes'].append(dict(hero='A',rounds={'15':100}))
        self.assertEqual(statistics(row)['shares'],{'甲':.5,'乙':.5})

    def test_exact_hero_window_weights_task_and_suite_isolation(self):
        points=[point(i,run='parent' if i<7 else 'current') for i in range(1,13)]
        for i,p in enumerate(points):p['card_power_statistics']=dict(protocol=PROTOCOL,valid_episodes=2,shares={'甲':i/12,'乙':1-i/12})
        points.extend([point(99,run='other'),point(98,suite='quick')])
        heroes=lineage_rankings(points,['parent','current'],['A','B'])['full']
        cards=card_rankings(points,['parent','current'],['A','B'])['full']
        self.assertEqual(cards['updates'],heroes['updates']);self.assertEqual(cards['weights'],heroes['weights'])
        self.assertAlmostEqual(sum(r['share'] for r in cards['rows']),1)
        expected=sum(w*(u-1)/12 for w,u in zip(heroes['weights'],heroes['updates']))
        self.assertAlmostEqual(next(r['share'] for r in cards['rows'] if r['name']=='甲'),expected)
        points[11].pop('card_power_statistics')
        partial=card_rankings(points,['parent','current'],['A','B'])['full']
        self.assertEqual(partial['points'],9);self.assertEqual(partial['missing_points'],1)
        self.assertEqual(partial['updates'],list(range(11,2,-1)))
        self.assertAlmostEqual(sum(r['share'] for r in partial['rows']),1)

    def test_absent_card_zero_and_usable_card_values_are_retained(self):
        row=dict(status='complete',episodes=[episode({'甲':1}),episode({'甲':1,'乙':1})])
        self.assertEqual(statistics(row)['shares'],{'甲':.75,'乙':.25})
        row['episodes'][0]['final_card_power']['shares']['甲']=float('nan')
        self.assertEqual(statistics(row)['shares'],{'甲':.75,'乙':.25})

    def test_different_total_does_not_hide_composition(self):
        row=dict(status='complete',episodes=[episode({'甲':1,'乙':3}),episode({'甲':10})])
        row['episodes'][0]['rounds']['15']=500
        row['episodes'][0]['final_card_power']['total']=450
        row['card_power_statistics']={}
        self.assertEqual(statistics(row)['shares'],{'甲':.625,'乙':.375})
        self.assertEqual(compact_evaluation(row)['card_power_statistics']['valid_episodes'],2)

    def test_partly_missing_episode_and_card_do_not_remove_other_data(self):
        row=dict(status='complete',episodes=[episode({'甲':1,'乙':3}),{},episode({'甲':2})])
        row['episodes'][0]['final_card_power']['powers']['坏记录']=float('nan')
        result=statistics(row)
        self.assertEqual(result['valid_episodes'],2)
        self.assertEqual(result['zero_power_episodes'],0)
        self.assertEqual(result['shares'],{'甲':.625,'乙':.375})

    def test_card_race_shares_use_card_race_and_include_neutral(self):
        # Card race codes: 0 terran, 1 zerg, 2 protoss, 3 neutral.
        cards=[SimpleNamespace(name='P',race=2),SimpleNamespace(name='Z',race=1),
               SimpleNamespace(name='T',race=0),SimpleNamespace(name='N',race=3)]
        env=SimpleNamespace(card_power=lambda card,sacrifice=0: 10,public_unit_values={})
        def power(**kwargs):
            for card in cards: env.card_power(card)
            return 40
        result=measure(env,power)
        self.assertEqual(result['race_protocol'],'final-card-race-shares-v1')
        self.assertEqual(result['race_shares'],[.25,.25,.25,.25])

    def test_measure_keeps_parts_when_total_has_another_basis(self):
        env=SimpleNamespace(public_unit_values={})
        env.card_power=lambda card,sacrifice=0:25
        def power(**kwargs):
            env.card_power(SimpleNamespace(name='甲'))
            return 100
        result=measure(env,power)
        self.assertEqual(result['total'],100)
        self.assertEqual(result['shares'],{'甲':1})

if __name__=='__main__':unittest.main()
