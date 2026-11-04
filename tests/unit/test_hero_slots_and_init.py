"""Hero-slot import of released teachers and random initialization from a template."""
import unittest

import torch

from scripts.init_policy import initialize
from sc2shop.gpu.hero_scope import prepare_hero_slots
from sc2shop.gpu.structured_policy import make_policy
from sc2shop.native.heroes import NAMES, SUPPORTED_NAMES

STUDENT = 'entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-2'


def checkpoint(hero_count, seed=0):
    torch.manual_seed(seed)
    model = make_policy(1378, 244, 256, STUDENT, 128, hero_count, ffn_width=128, policy_units=244)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return dict(model=state, architecture=dict(kind='gpu-'+STUDENT, features=1378, width=256, token_width=128,
                                               hero_count=hero_count, ffn_width=128))


class HeroVocabularyTest(unittest.TestCase):
    def test_sixty_four_ids_with_zagara_reserved(self):
        self.assertEqual(len(NAMES), 64)
        self.assertEqual(len(SUPPORTED_NAMES), 63)
        self.assertEqual(set(NAMES) - set(SUPPORTED_NAMES), {'扎加拉'})


class HeroSlotTest(unittest.TestCase):
    def test_current_vocabulary_is_unchanged(self):
        source = checkpoint(64)
        self.assertEqual(source['model']['hero.weight'].shape[0], 65)
        prepared, extension = prepare_hero_slots(source)
        self.assertIs(prepared, source)
        self.assertIsNone(extension)

    def test_teacher_vocabulary_gains_zero_zagara_row_only(self):
        source = checkpoint(63)
        prepared, extension = prepare_hero_slots(source)
        self.assertEqual(extension['kind'], 'heroes63-to64-weights-only')
        hero = prepared['model']['hero.weight']
        self.assertEqual(hero.shape[0], 65)
        self.assertTrue(torch.equal(hero[:64], source['model']['hero.weight']))
        self.assertFalse(hero[64].any())
        for name, tensor in source['model'].items():
            if name != 'hero.weight':
                self.assertTrue(torch.equal(prepared['model'][name], tensor), name)
        self.assertEqual(prepared['architecture']['hero_count'], 64)

    def test_other_vocabularies_are_refused(self):
        source = checkpoint(64)
        source['model']['hero.weight'] = source['model']['hero.weight'][:50]
        with self.assertRaises(ValueError):
            prepare_hero_slots(source)


class InitPolicyTest(unittest.TestCase):
    def test_random_weights_keep_template_shapes_but_not_values(self):
        template = checkpoint(64, seed=1)
        fresh = initialize(template, seed=7)
        self.assertEqual({k: v.shape for k, v in fresh['model'].items()},
                         {k: v.shape for k, v in template['model'].items()})
        self.assertFalse(torch.equal(fresh['model']['template.weight'], template['model']['template.weight']))
        self.assertEqual(fresh['architecture']['parameters'], 512940)
        self.assertEqual((fresh['update'], fresh['steps'], fresh['initialization']), (0, 0, dict(kind='random', seed=7)))
        again = initialize(template, seed=7)
        self.assertTrue(all(torch.equal(again['model'][k], v) for k, v in fresh['model'].items()))


if __name__ == '__main__':
    unittest.main()
