from unittest.mock import patch
from sc2shop.launching.dashboard_publication import PublicationProbe,verify
import pytest


def test_failure_is_retried_without_being_reported_as_ready(tmp_path):
    probe=PublicationProbe(tmp_path)
    with patch('sc2shop.launching.dashboard_publication.verify',side_effect=ValueError('curve missing')) as check:
        assert not probe.poll()['passed']
        probe.poll();assert check.call_count==1
    probe.next_check=0
    with patch('sc2shop.launching.dashboard_publication.verify',return_value={'passed':True}):
        assert probe.poll()['passed']


def test_registered_run_with_empty_curve_fails(tmp_path):
    from io import StringIO
    import json
    responses=[StringIO(json.dumps([dict(name=tmp_path.name)])),StringIO(json.dumps(dict(trajectories=[dict(
        name=tmp_path.name,evaluations=dict(count=0),metrics=dict(count=3))])))]
    with patch('urllib.request.urlopen',side_effect=responses):
        with pytest.raises(ValueError,match='curve samples'):verify(tmp_path)
