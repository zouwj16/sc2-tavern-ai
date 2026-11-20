import unittest
from sc2shop.rl.dashboard_modifications import describe
from tests.rule_data import requires_rule_data


class ModificationsTest(unittest.TestCase):
    def test_cuda_fixed_rules_do_not_require_hot_update_receipt(self):
        config=dict(backend='cuda-jax-ppo',freeze_end_turn=True,round_score_weights=[.5]*15,
            live_rules_effective=dict(pool_copies={'48':10,'51':9},reward_parameters=dict(
                round7_power_floor=5000,round8_power_floor=15000,round9_power_floor=25000,
                power_floor_penalty_coefficient=15,kerrigan_queen_bonus=25000,
                kerrigan_health_soft_cap=20000,kerrigan_health_excess_coefficient=.1)))
        rows=describe(config,dict(unit_reward_values={'VikingFighter':150,'VikingAssault':150},
            pool_names={'48':'折跃信标','51':'空中管制'}))
        ids={r['id'] for r in rows}
        self.assertEqual(ids,{'unit_values','power_floor','queen_bonus','kerrigan_cap','pool:48','pool:51','round_weights','freeze'})
        self.assertIn('折跃信标 卡池 10 张',str(rows))
        self.assertIn('普通维京 200 → 150',str(rows))
        self.assertNotIn('等待切换',str(rows))
        self.assertNotIn('热更新',str(rows))

    def test_current_only(self):
        plugin=dict(id='p',name='pool',description='initial',operations=[dict(type='card_pool_copies',card_id=48,card_name='折跃信标',copies=3)])
        rows=describe(dict(interventions=[plugin],race_power_coefficients={'protoss':1}),dict(battery_power_bonus=.25,drill_points_cap=12,drill_overflow_refund=False))
        self.assertEqual(rows[0]['label'],'折跃信标 卡池 3 张')
        self.assertEqual(rows[0]['source'],'JSON 插件')
        self.assertTrue(any(r['label']=='种族系数全部 1' for r in rows))
        self.assertFalse(any(r['source']=='JSON 插件' for r in describe({'interventions':None},{})))
        self.assertEqual(describe({},{}),[])

    def test_verified_gravity_rule(self):
        rows=describe({},dict(shield_melee=dict(shield='.5*V*log1p(extra/H)',melee=.6,gravity_full_support_fraction=.4,reflect_gravity_full_relief=True)))
        self.assertEqual(len(rows),3)
        self.assertIn('40%',rows[-1]['label'])
        self.assertIn('同卡反甲',rows[-1]['detail'])

    def test_ground_only_rule_shows_exclusions(self):
        rows=describe({},dict(shield_melee=dict(shield='log',ground_only=.6,gravity_full_support_fraction=.4)))
        self.assertIn('只能对地',rows[1]['label'])
        self.assertIn('解放者不计入',rows[1]['detail'])
        self.assertNotIn('近战',str(rows))

    def test_viking_exemption_is_shown_only_when_recorded_in_protocol(self):
        old=dict(shield='log',ground_only=.3,ground_only_excluded_units=['Queen','Infestor'])
        self.assertNotIn('维京',str(describe({},dict(shield_melee=old))))
        current=dict(old,ground_only_excluded_units=['Queen','Infestor','VikingAssault'])
        self.assertIn('维京',str(describe({},dict(shield_melee=current))))

    def test_ground_discount_shows_additional_units_for_new_runs(self):
        shield=dict(shield='log', ground_only=.3,
                    ground_discount_additional_units=['Liberator','LiberatorAG','Battlecruiser','Battlecruiser2'])
        row=next(row for row in describe({},dict(shield_melee=shield)) if row['id']=='ground_only')
        self.assertIn('普通解放者两种形态及普通战列巡航舰计入',row['detail'])
        self.assertNotIn('解放者不计入',row['detail'])

    def test_legacy_shield_only_protocol_does_not_invent_discount(self):
        rows=describe({},dict(shield_melee=dict(shield='legacy-log')))
        self.assertEqual([row['id'] for row in rows],['shield'])
        self.assertNotIn('melee',str(rows))
        self.assertNotIn('ground_only',str(rows))

    def test_liberator_exemption_is_shown_without_rewriting_historical_runs(self):
        shield=dict(shield='log',ground_only=.3,
                    ground_discount_additional_units=['Battlecruiser','Battlecruiser2'])
        row=next(row for row in describe({},dict(shield_melee=shield)) if row['id']=='ground_only')
        self.assertIn('普通战列巡航舰计入',row['detail'])
        self.assertIn('解放者不计入',row['detail'])

    def test_removed_tavern_reward_has_no_replacement_row(self):
        protocol=dict(battery_power_bonus=.25,early_tavern_bonuses=[.25,.25,.25])
        before=describe({},protocol)
        after=describe({},dict(protocol,early_tavern_bonuses=[0.,0.,0.]))
        self.assertEqual(after,[row for row in before if row['id']!='tavern'])

    def test_effective_values_show_map_original_and_hot_override(self):
        rows=describe({},dict(unit_reward_balance='unit-reward-only-v5'),
            dict(desired=dict(reward_values={'DarkTemplar':250,'DarkTemplarShakuras':250})))
        detail=next(row['detail'] for row in rows if row['id']=='unit_values')
        self.assertIn('普通维京 200 → 125',detail)
        self.assertIn('普通坦克 275 → 375',detail)
        self.assertIn('普通隐刀 250 → 250',detail)
        self.assertNotIn('225',detail)
        self.assertFalse(any(row['id']=='live_values' for row in rows))

    def test_spectre_reward_override_is_v6_only(self):
        current=next(row['detail'] for row in describe({},dict(unit_reward_balance='unit-reward-only-v6')) if row['id']=='unit_values')
        previous=next(row['detail'] for row in describe({},dict(unit_reward_balance='unit-reward-only-v5')) if row['id']=='unit_values')
        self.assertIn('幽魂 275 → 500',current)
        self.assertIn('普通坦克 275 → 375',current)
        self.assertNotIn('幽魂',previous)

    def test_support_reward_metadata_and_live_overrides(self):
        protocol=dict(unit_reward_balance='unit-reward-only-v6',unit_reward_values={'Queen':100,'Infestor':1000,'Viper':1000})
        detail=next(row['detail'] for row in describe({},protocol) if row['id']=='unit_values')
        self.assertIn('感染虫 250 → 1000',detail)
        self.assertIn('飞蛇 400 → 1000',detail)
        self.assertIn('虫后 175 → 100',detail)

    def test_shared_grouping_preserves_effective_queen_override(self):
        protocol=dict(hero_reward_protocol={'version':'heroes'},battery_power_bonus=.2,
            drill_points_cap=12,ordinary_buff_coefficient=.1,unit_aura_coefficients={'Raynor01':.08},
            kerrigan_health_threshold=5000,kerrigan_low=1.5,kerrigan_high=1,queen_fixed_power=10000)
        for config in ({},{'race_power_coefficients':{'zerg':.9}},{'race_power_coefficients':{'protoss':.5}}):
            rows=describe(config,protocol,dict(desired=dict(reward_parameters={'kerrigan_queen_bonus':15000})))
            ids=[row['id'] for row in rows]
            self.assertFalse(set(ids)&{'battery','drill','buffs','live_queen_bonus'})
            self.assertEqual(ids.count('heroes'),1)
            heroes=next(row['detail'] for row in rows if row['id']=='heroes')
            self.assertIn('护盾电池额外 +20%',heroes)
            self.assertIn('钻机点数上限 12',heroes)
            aura=next(row['detail'] for row in rows if row['id']=='auras')
            self.assertIn('前5000血 ×1.5',aura)
            self.assertIn('刀锋女王额外战力 15000',aura)
            self.assertNotIn('10000',aura)

    def test_historical_values_respect_protocol_version(self):
        detail=next(row['detail'] for row in describe({},dict(unit_reward_balance='terran-reward-only-v1')) if row['id']=='unit_values')
        self.assertIn('普通坦克 275 → 400',detail)
        self.assertNotIn('精英风暴',detail)

    @requires_rule_data
    def test_exploration_overrides_resolve_map_originals_and_names(self):
        values = dict(HunterKiller=375, InfestedTerranCampaign=150,
            InfestedTerranCampaignElite=225, InfestedAbomination=412.5,
            InfestedAbominationBurrowed=412.5, InfestedAbominationElite=600,
            Lurker=400, LurkerBurrowed=400, LurkerMP=400, LurkerMPBurrowed=400)
        rows = describe({}, dict(unit_reward_balance='unit-reward-only-v5'),
            dict(desired=dict(reward_values=values)))
        detail = next(row['detail'] for row in rows if row['id']=='unit_values')
        for expected in ('精英刺蛇 275 → 375', '感染人 100 → 150',
                         '精英感染人 150 → 225', '畸变体 275 → 412.5',
                         '畸变体（埋地） 275 → 412.5', '精英畸变体 400 → 600',
                         '潜伏者 300 → 400'):
            self.assertIn(expected, detail)
        self.assertNotIn('原值未记录', detail)
        self.assertEqual(detail.count('潜伏者'), 1)

    @requires_rule_data
    def test_unlisted_hot_unit_uses_economic_price_not_reward_price(self):
        rows = describe({}, {}, dict(desired=dict(reward_values={'Marine': 80})))
        detail = next(row['detail'] for row in rows if row['id']=='unit_values')
        self.assertIn('Marine 50 → 80', detail)


if __name__=='__main__':unittest.main()
