import copy
import unittest
from sc2shop.rl.dashboard_history import audited_combo_replacement


class ComboHistoryTests(unittest.TestCase):
    def test_exact_tested_candidate_links_without_claiming_model_retained(self):
        retained={'schema','spec','update','steps','python_rng','numpy_rng','torch_rng'}
        migration=dict(passed=True,model_replacement_exact=True,optimizer_candidate_base_verified=True,
            schema_hash='schema',source_schema_hash='schema',code_hash='code',source_code_hash='code',
            reset_parameters=['action_head.weight','kind_head.bias'],
            candidate=dict(candidate_sha256='a'*64,parent_sha256='b'*64))
        evaluation=dict(passed=True,candidate_sha256='a'*64,parent=dict(sha256='b'*64))
        self.assertTrue(audited_combo_replacement(migration,retained,evaluation))
        for key,value in [('model_replacement_exact',False),('optimizer_candidate_base_verified',False),('source_schema_hash','wrong')]:
            bad=copy.deepcopy(migration);bad[key]=value
            self.assertFalse(audited_combo_replacement(bad,retained,evaluation))
        self.assertFalse(audited_combo_replacement(migration,retained,dict(evaluation,candidate_sha256='c'*64)))
        self.assertFalse(audited_combo_replacement(migration,retained-{'steps'},evaluation))


if __name__=='__main__':unittest.main()
