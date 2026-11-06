import hashlib
import json

import pytest

from scripts.evaluate_checkpoint import teacher_config


def test_frozen_teacher_identity_is_required(tmp_path):
    checkpoint = tmp_path/'model.pt'
    checkpoint.write_bytes(b'frozen-teacher')
    entry = dict(checkpoint=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    config = dict(teachers=[entry.copy() for _ in range(4)], router_scales=[1., .9, .8, .95])
    (tmp_path/'gpu_config.json').write_text(json.dumps(config))
    assert teacher_config(tmp_path) == config
    checkpoint.write_bytes(b'replaced-teacher')
    with pytest.raises(ValueError, match='checksum missing or changed'):
        teacher_config(tmp_path)


def test_current_registry_cannot_replace_missing_frozen_hash(tmp_path):
    checkpoint = tmp_path/'model.pt'
    checkpoint.write_bytes(b'teacher')
    config = dict(teachers=[dict(checkpoint=str(checkpoint))]*4, router_scales=[1.]*4)
    (tmp_path/'gpu_config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='checksum missing or changed'):
        teacher_config(tmp_path)


def test_non_distillation_run_is_rejected(tmp_path):
    (tmp_path/'gpu_config.json').write_text('{}')
    with pytest.raises(ValueError, match='four-base-teacher'):
        teacher_config(tmp_path)
