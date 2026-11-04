import unittest
from sc2shop.gpu.hero_scope import balanced_heroes,hero_mask


class HeroScopeTests(unittest.TestCase):
    def test_specialist_overrides_all_hero_pool_without_shrinking_budget(self):
        profile={'hero':'斯旺','hero_pool':['工蜂','副官']}
        self.assertEqual(balanced_heroes(profile,384),[35]*384)
        self.assertEqual(hero_mask(profile),1<<34)

    def test_default_and_subset(self):
        self.assertEqual(balanced_heroes({},126),list(range(1,64))*2)
        self.assertEqual(hero_mask({}),(1<<63)-1)
        self.assertEqual(balanced_heroes({'hero_pool':['斯旺','副官','斯旺']},5),[35,2,35,2,35])

    def test_bad_name_rejected(self):
        with self.assertRaises(ValueError):hero_mask({'hero':'not-a-hero'})
