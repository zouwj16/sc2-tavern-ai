import tempfile
import unittest
from pathlib import Path
from sc2shop.rl.net_objective import penalty,chart_summary


class NetObjectiveTest(unittest.TestCase):
    def test_penalty_is_per_episode_before_averaging(self):
        profile=dict(round_score_weights=[1.]*15,live_rules_effective=dict(reward_parameters=dict(
            round7_power_floor=100,round8_power_floor=0,round9_power_floor=0,power_floor_penalty_coefficient=10)))
        episodes=[dict(objective=1000,rounds={7:50,8:0,9:0}),dict(objective=2000,rounds={7:150,8:0,9:0})]
        row=dict(suite_id='test',update=1,statistics=dict(mean=1500),episodes=episodes)
        with tempfile.TemporaryDirectory() as folder:
            result=chart_summary(row,profile,Path(folder))
            self.assertEqual(result['net_objective_statistics']['mean'],1250)
            self.assertEqual(result['power_floor_penalty_statistics']['mean'],250)
            del row['episodes']
            self.assertEqual(chart_summary(row,profile,Path(folder)),dict(row,**{k:result[k] for k in (
                'net_objective_statistics','power_floor_penalty_statistics')}))
            row['update']=2
            self.assertNotIn('net_objective_statistics',chart_summary(row,profile,Path(folder)))

    def test_zero_and_weighted_penalty(self):
        self.assertEqual(penalty({'7':50,'8':200,'9':100},[.5]*15,[0]*6+[100]*3+[0]*6,10),250)
        self.assertEqual(penalty({7:50,8:0,9:0},[1]*15,[0]*6+[100]*3+[0]*6,0),0)
