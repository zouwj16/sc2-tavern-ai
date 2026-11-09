import hashlib

import pytest

from sc2shop.launching.gpu import bind_scenario_bank


def test_resume_uses_verified_new_copy_without_original_runtime(tmp_path):
    payload=b'private binary worlds\0'*200
    bank=tmp_path/'scenario-bank.pt';bank.write_bytes(payload)
    spec=dict(bank='/removed/old-runtime/scenario-bank.pt',sha256=hashlib.sha256(payload).hexdigest(),probability=.15)
    config=dict(scenario_reset=spec)
    bind_scenario_bank(config,tmp_path)
    assert config['scenario_reset']['bank']==str(bank)
    assert config['scenario_reset']['probability']==.15


def test_corrupt_copy_cannot_be_bound(tmp_path):
    (tmp_path/'scenario-bank.pt').write_bytes(b'changed')
    config=dict(scenario_reset=dict(bank='old',sha256=hashlib.sha256(b'original').hexdigest()))
    with pytest.raises(ValueError,match='checksum'):
        bind_scenario_bank(config,tmp_path)
    assert config['scenario_reset']['bank']=='old'


def test_ordinary_resume_needs_no_bank(tmp_path):
    config=dict(batch=4096)
    bind_scenario_bank(config,tmp_path)
    assert config==dict(batch=4096)
