import unittest
from collections import Counter
from unittest.mock import Mock

from sc2shop.native.heroes import NAMES,hero_for_seed
from sc2shop.rl.sampling.hero_distribution import acceptance,select_seed
from sc2shop.rl.sampling.vector import Slot,training_seed


class HeroDistributionTests(unittest.TestCase):
    def test_twenty_percent_and_replay(self):
        chances=acceptance(NAMES,{'虫后':.2})
        next_seed=47
        counts=Counter()
        for _ in range(20000):
            selected,next_seed=select_seed(next_seed,512,training_seed,NAMES,chances)
            counts[hero_for_seed(selected,NAMES)]+=1
            self.assertEqual((next_seed-47)%512,0)
        self.assertLess(abs(counts['虫后']/20000-.2),.01)
        self.assertEqual(set(counts),set(NAMES))
        self.assertEqual(select_seed(next_seed,512,training_seed,NAMES,chances),
                         select_seed(next_seed,512,training_seed,NAMES,chances))

    def test_slot_only_changes_new_training_resets(self):
        slot=Slot.__new__(Slot)
        slot.env=Mock(hero='',hero_pool=NAMES,_live_pending=({},))
        slot.env.reset.return_value=({'mask':[True]}, {})
        slot.stepper=Mock()
        slot.next_seed,slot.stride,slot.seed_mapping=47,512,'virtual'
        slot.reset()
        slot.env.reset.assert_called_with(47)
        self.assertEqual(slot.next_seed,559)
        slot.env._live_pending=({'hero_probabilities':{'虫后':.2}},)
        slot.reset(123)
        slot.env.reset.assert_called_with(123)
        self.assertEqual(slot.next_seed,559)
        expected,nxt=select_seed(559,512,training_seed,NAMES,acceptance(NAMES,{'虫后':.2}))
        slot.reset()
        slot.env.reset.assert_called_with(expected)
        self.assertEqual(slot.next_seed,nxt)

    def test_rule_documents_keep_old_digests(self):
        from sc2shop.native.live_rules import empty_plan,normalize,effective,validate_effective
        rules=Mock()
        plan=normalize(empty_plan(),rules)
        self.assertNotIn('hero_probabilities',plan['permanent'])
        old=effective(plan,0,rules)[0]
        self.assertNotIn('hero_probabilities',old)
        self.assertEqual(validate_effective(old,rules),old)
        plan['permanent']['hero_probabilities']={'虫后':.2}
        new=effective(normalize(plan,rules),0,rules)[0]
        self.assertEqual(validate_effective(new,rules)['hero_probabilities'],{'虫后':.2})


if __name__=='__main__':unittest.main()
