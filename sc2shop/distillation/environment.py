"""Resolve a distillation environment from a training profile or explicit config."""
import json
from pathlib import Path


def load_environment(root, path):
    root = Path(root)
    read = lambda file: json.loads(file.read_text('utf8'))
    specification = read(root/path)
    if 'profile' not in specification:
        return specification
    from sc2shop.native.live_rules import effective, normalize
    from sc2shop.native.rules import load_rules
    profile = read(root/specification['profile'])
    rules = load_rules()
    document, _ = effective(normalize(profile['initial_live_rules'], rules), 0, rules)
    return {**profile['config'], 'live_rules_effective': document, **specification.get('overrides', {})}


def load_formal_environment(root, path):
    """Resolve online distillation rules without invalidating their signed snapshot."""
    from sc2shop.rl.evaluation_pool import formal_pool
    return formal_pool(load_environment(root, path))
