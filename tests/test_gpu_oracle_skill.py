from pathlib import Path
import tempfile
import unittest

import torch


class OracleCudaTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_oracle_skill_pages_cannot_cancel_but_ordinary_upgrades_can(self):
        from sc2shop.gpu.diagnostics import Inspector, action_id
        from sc2shop.gpu.runtime import DeviceStorage
        from sc2shop.native.heroes import NAMES
        from sc2shop.native.state import Action

        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            env = DeviceStorage(1, build, training=True)
            evaluation = DeviceStorage(1, build)
            oracle = NAMES.index('先知') + 1
            env.reset(torch.tensor([17], device='cuda'),
                      torch.tensor([oracle], device='cuda', dtype=torch.int32),
                      torch.tensor([8190], device='cuda', dtype=torch.int32))
            inspector = Inspector(env, build)
            layout = inspector.layout['World']
            words = env.state.view(torch.int32)
            values = env.state.view(torch.float32)
            words[0, layout['shop'] // 4 + 1] = 2
            gas = layout['player'] // 4 + env.metadata.players['gv_玩家的瓦斯数']
            values[0, gas] = 3

            def step(action, legal=True):
                index = action_id(action)
                self.assertEqual(env.observe()[3][0, index].item(), legal)
                env.step(torch.tensor([index], device='cuda'), autoreset=False)

            cancel = Action('choice_button')
            skill = action_id(Action('hero_skill'))
            step(Action('buy', 1))
            step(Action('upgrade_card', 1))
            step(cancel)
            self.assertEqual(values[0, gas].item(), 3)
            step(Action('hero_skill'))
            step(Action('position', 1))
            def blocked_cancel():
                evaluation.state.copy_(env.state)
                self.assertFalse(evaluation.observe()[3][0, action_id(cancel)].item())
                step(cancel, legal=False)

            blocked_cancel()
            step(Action('choose', 4))
            blocked_cancel()
            step(Action('choose', 1))
            self.assertFalse(env.observe()[3][0, skill].item())
            self.assertEqual(words[0, layout['choice_count'] // 4].item(), 0)
            card = inspector.layout['Card']
            upgrades = (layout['board'] + card['size'] + card['upgrades']) // 4
            self.assertEqual(words[0, upgrades].item(), 5)


if __name__ == '__main__':
    unittest.main()
