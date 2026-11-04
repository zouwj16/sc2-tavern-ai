import copy
import math
import unittest
from sc2shop.rl.dashboard_rankings import hero_statistics, rankings, lineage_rankings, evaluation_views, unified_evaluations
from sc2shop.rl.dashboard_history import compact_evaluation


def point(update,a=100,b=200,suite='full',protocol='same',run='current'):
    return dict(update=update,steps=update*100,suite=suite,suite_id=protocol,status='complete',source_run=run,
                power_metrics_protocol='raw-and-final-neutral-v1',
                hero_power_statistics={'A':dict(mean=a,n=2),'B':dict(mean=b,n=2)})


class RankingTests(unittest.TestCase):
    def test_null_hero_statistics_without_declared_heroes(self):
        row=dict(point(1),hero_power_statistics=None,hero_objective_statistics=None)
        views=evaluation_views([row],['current'],[])
        for view in ('recent','rolling'):
            self.assertEqual(views[view]['heroes']['rows'],[])
            self.assertEqual(views[view]['heroes_objective']['rows'],[])
        self.assertEqual(rankings([point(1)],'current',None)['full']['points'],1)
        self.assertEqual(rankings([row],'current',['A','B'])['full']['rows'],[])

    def test_objective_ranking_uses_actual_totals_and_keeps_negative_scores(self):
        data=[]
        for update,values in ((1,(-30,20)),(2,(100,-10))):
            row=point(update,a=1,b=900)
            row['episodes']=[dict(hero=h,objective=v,rounds={'15':p})
                             for h,v,p in zip(('A','B'),values,(1,900))]
            data.append(compact_evaluation(row))
        views=evaluation_views(data,['current'],['A','B'])
        self.assertEqual(views['recent']['heroes']['rows'][0]['hero'],'B')
        scores=views['recent']['heroes_objective']['rows']
        self.assertEqual([(r['hero'],r['score']) for r in scores],[('A',100),('B',-10)])
        rolling=views['rolling']['heroes_objective']
        self.assertEqual(rolling['updates'],[2,1])
        self.assertAlmostEqual(rolling['rows'][0]['score'],sum(w*v for w,v in zip(rolling['weights'],(100,-30))))
        self.assertEqual(evaluation_views([point(1)],['current'],['A','B'])['recent']['heroes_objective']['rows'],[])

    def test_unified_views_share_points_without_duplicate_or_final_leakage(self):
        data=[point(i,a=i,b=20-i,suite='quick' if i%2 else 'full') for i in range(12)]
        data += [point(11,a=100),point(12,a=999,suite='final'),dict(point(13),status='failed')]
        views=evaluation_views(data,['current'],['A','B'])
        self.assertEqual(len(unified_evaluations(data)),12)
        self.assertEqual(views['recent']['heroes']['updates'],[11])
        self.assertEqual(views['rolling']['heroes']['updates'],list(range(11,1,-1)))
        self.assertEqual(next(r['score'] for r in views['recent']['heroes']['rows'] if r['hero']=='A'),100)
        self.assertEqual(views['recent']['heroes']['rows'][0]['episodes'],2)

    def test_public_result_composition_survives_compaction_and_transport(self):
        from sc2shop.rl.dashboard_transport import ChartTransport
        for suite in ('full','quick'):
            with self.subTest(suite=suite):
                row=dict(point(7,suite=suite),hero_race_statistics={
                    'A':dict(shares=[.2,.3,.5],n=2),'B':dict(shares=[.6,.1,.3],n=2)})
                compact=compact_evaluation(row)
                ranking=lineage_rankings([compact],['current'],['A','B'])
                payload=dict(trajectories=[dict(name='current',metrics=[],evaluations=[compact],hero_rankings=ranking)])
                actual=ChartTransport().encode(payload,{})['trajectories'][0]['hero_rankings'][suite]
                self.assertEqual(len(actual['rows']),2)
                for hero in actual['rows']:
                    self.assertEqual(hero['race_shares'],row['hero_race_statistics'][hero['hero']]['shares'])
                self.assertEqual(actual['composition']['update'],7)

    def test_legacy_power_is_retained_and_annotated(self):
        old = point(1, a=999999)
        old.pop('power_metrics_protocol')
        result = lineage_rankings([old, point(2)], ['current'], ['A','B'])['full']
        self.assertEqual(result['updates'], [2,1])
        self.assertEqual(result['power_protocols'], ['raw-and-final-neutral-v1','legacy'])

    def test_unit_and_card_race_modes_include_neutral(self):
        data=[point(1)]
        data[0]['hero_race_statistics']={'A':dict(
            shares=[.2,.3,.5],n=2,
            unit_shares=[.2,.3,.4,.1],
            card_shares=[.1,.2,.3,.4])}
        row=next(r for r in lineage_rankings(data,['current'],['A','B'])['full']['rows']
                 if r['hero']=='A')
        self.assertEqual(row['race_shares'],[.2,.3,.5])
        self.assertEqual(row['race_shares_unit'],[.2,.3,.4,.1])
        self.assertEqual(row['race_shares_card'],[.1,.2,.3,.4])
        view=evaluation_views(data,['current'],['A','B'])['recent']['heroes']
        shown=next(r for r in view['rows'] if r['hero']=='A')
        self.assertEqual(shown['race_shares_unit'],[.2,.3,.4,.1])
        self.assertEqual(shown['race_shares_card'],[.1,.2,.3,.4])
        self.assertEqual(shown['race_points_card'],1)

    def test_missing_card_races_do_not_become_unit_or_neutral_shares(self):
        data=[point(1),point(2)]
        data[0]['hero_race_statistics']={'A':dict(n=2,shares=[.2,.3,.5],card_shares=[.1,.2,.3,.4])}
        data[1]['hero_race_statistics']={'A':dict(n=2,shares=[.4,.3,.3])}
        shown=evaluation_views(data,['current'],['A','B'])['rolling']['heroes']
        a=next(r for r in shown['rows'] if r['hero']=='A')
        self.assertEqual(a['race_shares_card'],[.1,.2,.3,.4])
        self.assertEqual(a['race_points_card'],1)
        self.assertEqual(shown['points'],2)
        self.assertEqual(next(r for r in shown['rows'] if r['hero']=='B')['race_points_card'],0)

    def test_composition_is_measured_separately_without_changing_score(self):
        data=[point(1)]
        data[0]['hero_race_statistics']={'A':dict(shares=[.5,.25,.25]),'B':dict(shares=[0,0,0])}
        result=lineage_rankings(data,['current'],['A','B'])['full']
        a=next(row for row in result['rows'] if row['hero']=='A')
        self.assertEqual(a['race_shares'],[.5,.25,.25]);self.assertEqual(a['score'],100)
        self.assertNotIn('race_shares',result['rows'][0])
        self.assertEqual(result['composition']['update'],1)
        unrelated=dict(point(40,run='unrelated'),hero_race_statistics={'A':dict(shares=[.1,.2,.7])})
        self.assertEqual(next(r for r in lineage_rankings([*data,unrelated],['current'],['A','B'])['full']['rows'] if r['hero']=='A')['race_shares'],[.5,.25,.25])

    def test_continuation_inherits_history_across_protocols(self):
        data=[point(1,a=9000,run='parent')]
        result=lineage_rankings(data,['parent','current'],['A','B'])['full']
        self.assertEqual(result['inherited_points'],1);self.assertEqual(result['source_runs'],['parent'])
        data.append(point(2,a=10,protocol='new'))
        result=lineage_rankings(data,['parent','current'],['A','B'])['full']
        self.assertEqual(result['updates'],[2,1]);self.assertEqual(result['inherited_points'],1)
        self.assertEqual(result['suite_ids'],['new','same'])
        self.assertAlmostEqual(result['rows'][0]['score'],(20*10+(20-19/9)*9000)/(40-19/9))

    def test_continuation_uses_ten_complete_points_and_excludes_other_runs(self):
        data=[point(i,run='parent') for i in range(1,13)] + [point(13,run='current',protocol='new'),
              point(14,run='other'),point(15,suite='quick'),
              dict(point(16),hero_power_statistics={'A':dict(mean=1,n=2)})]
        result=lineage_rankings(data,['parent','current'],['A','B'])
        self.assertEqual(result['full']['updates'],list(range(13,3,-1)))
        self.assertEqual(result['full']['inherited_points'],9)
        self.assertEqual(result['quick']['updates'],[15])

    def test_uses_bonus_round15_not_objective_or_base(self):
        row=dict(status='complete',episodes=[dict(hero='A',rounds={'15':v},objective=9999,base_rounds={'15':1}) for v in (100,300)])
        self.assertEqual(hero_statistics(row),{'A':dict(mean=200,n=2)})
        for value in (float('nan'),-1,None):
            bad=copy.deepcopy(row);bad['episodes'][0]['rounds']['15']=value
            self.assertEqual(hero_statistics(bad),{})
        row['status']='failed';self.assertEqual(hero_statistics(row),{})

    def test_weighted_latest_ten_and_each_hero_mean(self):
        result=rankings([point(i,a=i,b=1) for i in range(1,13)],'current',['A','B'])['full']
        self.assertEqual(result['updates'],list(range(12,2,-1)))
        self.assertAlmostEqual(sum(result['weights']),1)
        self.assertAlmostEqual(result['weights'][0]/result['weights'][-1],20)
        # Independent linear-weight definition, newest point receives 20.
        expected=sum((180-19*i)*(12-i) for i in range(10))/sum(180-19*i for i in range(10))
        self.assertAlmostEqual(result['rows'][0]['score'],expected)
        self.assertEqual(result['rows'][0]['hero'],'A')
        self.assertEqual(result['rows'][0]['percent'],100)
        self.assertEqual(result['rows'][0]['episodes'],20)

    def test_short_history_and_eval_update_changes_ranking(self):
        first=point(1,a=100,b=200)
        result=rankings([first],'current',['A','B'])['full']
        self.assertEqual(result['weights'],[1]);self.assertEqual(result['rows'][0]['hero'],'B')
        second=point(2,a=1000,b=0)
        result=rankings([first,second],'current',['A','B'])['full']
        self.assertEqual(result['rows'][0]['hero'],'A')
        self.assertAlmostEqual(result['rows'][0]['score'],(20*1000+(20-19/9)*100)/(40-19/9))

    def test_suite_stage_protocol_failures_and_missing_heroes(self):
        data=[point(1,a=999999,run='parent'),point(2,a=999999,protocol='old'),point(3),
              point(4,a=700,b=10,suite='quick'),dict(point(5),status='failed'),
              dict(point(6),hero_power_statistics={'A':dict(mean=999999,n=2)})]
        result=rankings(data,'current',['A','B'])
        self.assertEqual(result['full']['updates'],[3])
        self.assertEqual(result['quick']['updates'],[4])
        self.assertEqual(result['full']['rows'][0]['hero'],'B')
        self.assertEqual(result['quick']['rows'][0]['hero'],'A')
        data.append(point(7,protocol='new'))
        self.assertEqual(rankings(data,'current',['A','B'])['full']['updates'],[7])

    def test_zero_tie_and_empty(self):
        result=rankings([point(1,a=0,b=0)],'current',['A','B'])['full']
        self.assertEqual([r['rank'] for r in result['rows']],[1,1])
        self.assertEqual([r['percent'] for r in result['rows']],[0,0])
        self.assertEqual(rankings([],'current',['A'])['full']['rows'],[])


if __name__=='__main__':unittest.main()
