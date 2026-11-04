"""Public defaults plus an untracked, machine-local deployment configuration."""
import json
import os
from copy import deepcopy
from pathlib import Path

LOCAL_FILE = '.sc2-local.json'


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def local_settings(directory):
    path = Path(directory)/LOCAL_FILE
    return json.loads(path.read_text('utf8')) if path.is_file() else {}


def load_defaults(repository, data_root=None):
    repository = Path(repository)
    result = json.loads((repository/'configs/launch/defaults.json').read_text('utf8'))
    directories = [repository]
    if data_root is not None and Path(data_root) != repository:
        directories.append(Path(data_root))
    for directory in directories:
        result = merge(result, local_settings(directory))
    if os.environ.get('SC2_LOCAL_CONFIG'):
        result = merge(result, json.loads(Path(os.environ['SC2_LOCAL_CONFIG']).read_text('utf8')))
    return result


def apply_environment(data_root, environment=None):
    environment = dict(os.environ if environment is None else environment)
    local = local_settings(data_root)
    if environment.get('SC2_LOCAL_CONFIG'):
        local = merge(local, json.loads(Path(environment['SC2_LOCAL_CONFIG']).read_text('utf8')))
    for key, variable in (('jax_deps', 'SC2_JAX_DEPS'), ('asset_root', 'SC2_ASSET_ROOT'), ('rule_data', 'SC2SHOP_DATA_ROOT')):
        if local.get(key):
            environment.setdefault(variable, str(local[key]))
    return environment
