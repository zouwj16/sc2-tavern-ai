import copy
from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest

from sc2shop.native.card_bans import read_ban_file
from sc2shop.native.environment import NativeEconomy
from sc2shop.native.pool import CardPool
from sc2shop.native.rules import load_rules


class CardBanTests(unittest.TestCase):
    def test_pool_excludes_bans_from_draw_discovery_and_returns(self):
        rules = load_rules()
        original = CardPool(rules, range(1, 13))
        pool = CardPool(rules, range(1, 13), [69, 73])
        for tid, count in enumerate(original.remaining):
            self.assertEqual(pool.remaining[tid], 0 if tid in (69, 73) else count)
        self.assertGreater(pool.remaining[58], 0)  # Karax remains available.
        self.assertGreater(pool.remaining[37], 0)  # Zerg aerial card remains available.
        pool.return_card(69); pool.return_card(73)
        self.assertEqual(pool.remaining[69] + pool.remaining[73], 0)
        rng = random.Random(7)
        for _ in range(100):
            self.assertFalse({69, 73} & set(pool.prepare_discover(rng)))
        while any(pool.remaining):
            self.assertNotIn(pool.draw(rng), (69, 73))

    def test_snapshot_restore_keeps_policy_and_rejects_reintroduction(self):
        env = NativeEconomy(banned_cards=[69, 73]); env.reset(17)
        saved = env.get_state()
        env.set_state(saved)
        self.assertEqual(saved, env.get_state())
        other = NativeEconomy(); other.reset(17)
        with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
            other.set_state(saved)
        with self.assertRaises(ValueError):
            env.pool.restore(CardPool(env.rules, range(1, 13)).snapshot())
        with self.assertRaises(ValueError):
            env.pool.restore(replace(saved.pool, candidates=((0, 1, 69),)))
        for tid in (69, 73):
            with self.assertRaises(ValueError): env._receive_card(tid)
            with self.assertRaises(ValueError): env._enter_card(tid, 1)

    def test_extra_discovery_and_json_validation(self):
        env = NativeEconomy(banned_cards=[69, 73]); env.reset(17)
        for _ in range(500):
            self.assertNotIn(env._conditional_discover(), (69, 73))
        file = Path(__file__).resolve().parents[1]/'configs/training/card_bans/void_growth.json'
        self.assertEqual(read_ban_file(file), [69, 73])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'bans.json'
            for data in ({'version': 1, 'banned_cards': [True]},
                         {'version': 1, 'banned_cards': [69, 69]},
                         {'version': 1, 'banned_cards': [9999]},
                         {'version': 1, 'banned_cards': [69], 'names': {'69': 'wrong'}}):
                file.write_text(json.dumps(data), 'utf8')
                with self.assertRaises(ValueError): read_ban_file(file)

    def test_empty_bans_preserve_rng_observations_and_rewards(self):
        a = NativeEconomy(); b = NativeEconomy(banned_cards=[])
        a.reset(123); b.reset(123)
        rng = random.Random(123)
        for _ in range(100):
            self.assertEqual(a.get_state(), b.get_state())
            if a.state.done: break
            action = rng.choice(a.legal_actions())
            x = a.step(action); y = b.step(action)
            self.assertEqual(x[1:], y[1:])


if __name__ == '__main__': unittest.main()
