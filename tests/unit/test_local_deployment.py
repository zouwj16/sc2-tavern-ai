"""Real deployment boundaries: local settings, sealed recipes and asset HTTP routes."""
import json
from pathlib import Path
import threading
import urllib.request
from unittest.mock import patch

from sc2shop.launching import settings, gpu
from sc2shop.rl.evaluation_sampling import default_budget


def test_local_defaults_are_separate_and_runtime_environment_is_explicit(tmp_path):
    repo = tmp_path/'repo'; data = tmp_path/'data'
    (repo/'configs/launch').mkdir(parents=True); data.mkdir()
    public = dict(root='.', storage_root='runs', remote={'port': 22})
    (repo/'configs/launch/defaults.json').write_text(json.dumps(public))
    (repo/settings.LOCAL_FILE).write_text(json.dumps(dict(root=str(data), remote={'host': 'private-host'})))
    (data/settings.LOCAL_FILE).write_text(json.dumps(dict(jax_deps=str(data/'deps'), asset_root=str(data/'art'))))
    merged = settings.load_defaults(repo, data)
    assert merged['remote'] == dict(port=22, host='private-host')
    assert merged['root'] == str(data)
    assert public == dict(root='.', storage_root='runs', remote={'port': 22})
    with patch('sc2shop.launching.compilation_cache.repair_metadata'):
        env = gpu.jax_environment(data, repo, base={})
    assert env['SC2_JAX_DEPS'] == str(data/'deps')
    assert env['SC2_ASSET_ROOT'] == str(data/'art')
    selected = tmp_path/'selected.json'
    selected.write_text(json.dumps(dict(asset_root=str(data/'other-art'))))
    assert settings.apply_environment(data, {'SC2_LOCAL_CONFIG':str(selected)})['SC2_ASSET_ROOT'] == str(data/'other-art')


def test_all_maintained_ppo_profiles_have_64_games_for_each_hero():
    root = Path(__file__).resolve().parents[2]
    for name in ('ppo.json', 'ppo_specialist.json', 'ppo_smoke.json', 'student_finetune.json'):
        profile = json.loads((root/'configs/training'/name).read_text('utf8'))
        expected = default_budget(profile['config'])
        assert profile['config']['eval_episodes'] == expected
        assert profile['config']['eval_full_episodes'] == expected
        assert profile['gpu']['evaluation_episodes'] == expected
    assert default_budget({'hero': '斯旺'}) == 4032


def test_installed_assets_restore_chinese_names_icons_and_portraits(tmp_path, monkeypatch):
    from sc2shop.rl import dashboard_rankings as ranks
    from sc2shop.rl.dashboard import make_server
    art = tmp_path/'assets'; art.mkdir()
    (art/'unit_manifest.json').write_text(json.dumps({'units': {'Marine': {'name': '陆战队员 /// Marine', 'file': 'marine.png'}}}))
    (art/'marine.png').write_bytes(b'unit-image')
    (art/'hero-portraits.json').write_text('{}')
    (art/'hero-portraits.jpg').write_bytes(b'portrait-image')
    monkeypatch.setenv('SC2_ASSET_ROOT', str(art))
    ranks.unit_display_assets.cache_clear(); ranks.unit_display_names.cache_clear()
    server = make_server(tmp_path/'runs', 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        assert ranks.unit_display_names()['Marine'] == '陆战队员'
        for route, expected in [('/assets/marine.png', b'unit-image'), ('/hero-portraits.jpg', b'portrait-image'), ('/api/hero-portraits', b'{}')]:
            with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}'+route) as response:
                assert response.read() == expected
    finally:
        server.shutdown(); server.server_close(); thread.join()
        ranks.unit_display_assets.cache_clear(); ranks.unit_display_names.cache_clear()
