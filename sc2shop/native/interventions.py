"""Versioned, data-only intervention plugins. Workers never read mutable files.

Add a validated operation handler here to extend the plugin format. Unknown
operations and conflicting writes fail before a training environment is created.
"""
import hashlib
import json
from pathlib import Path
import re


def _pool_copies(operation, rules):
    if set(operation) != {'type', 'card_id', 'card_name', 'copies'}:
        raise ValueError('card_pool_copies requires type, card_id, card_name, copies')
    identity, count = operation['card_id'], operation['copies']
    if type(identity) is not int or identity not in rules.templates:
        raise ValueError('Unknown intervention card ID')
    card = rules.templates[identity]
    if operation['card_name'] != card.name:
        raise ValueError('Intervention card name does not match ID')
    if card.identity in (2, 3, 4) or not 1 <= card.tier <= 6:
        raise ValueError('Intervention card cannot enter the ordinary pool')
    if type(count) is not int or not 0 <= count <= 1000:
        raise ValueError('Pool copies must be an integer in 0..1000')
    return dict(type='card_pool_copies', card_id=identity, card_name=card.name, copies=count)


OPERATIONS = {'card_pool_copies': _pool_copies}


def normalize(plugins, rules=None):
    if plugins is None:
        return []
    if not isinstance(plugins, (list, tuple)):
        raise ValueError('interventions must be a list of plugin documents')
    if rules is None:
        from .rules import load_rules
        rules = load_rules()
    result, ids, writes = [], set(), set()
    for plugin in plugins:
        if not isinstance(plugin, dict) or set(plugin) != {'version', 'id', 'name', 'description', 'operations'}:
            raise ValueError('Invalid intervention plugin fields')
        if type(plugin['version']) is not int or plugin['version'] != 1:
            raise ValueError('Unsupported intervention version')
        identity = plugin['id']
        if not isinstance(identity, str) or not re.fullmatch(r'[a-z0-9][a-z0-9._-]{0,79}', identity) or identity in ids:
            raise ValueError('Invalid or duplicate intervention ID')
        if any(not isinstance(plugin[k], str) or not plugin[k].strip() or len(plugin[k]) > 1000 for k in ('name','description')):
            raise ValueError('Intervention name/description required')
        if not isinstance(plugin['operations'], list) or not plugin['operations']:
            raise ValueError('Intervention operations required')
        operations = []
        for operation in plugin['operations']:
            if not isinstance(operation, dict) or operation.get('type') not in OPERATIONS:
                raise ValueError('Unknown intervention operation')
            op = OPERATIONS[operation['type']](operation, rules)
            key = (op['type'], op['card_id'])
            if key in writes:
                raise ValueError('Conflicting intervention writes: '+str(key))
            writes.add(key); operations.append(op)
        ids.add(identity)
        result.append(dict(version=1, id=identity, name=plugin['name'], description=plugin['description'], operations=operations))
    return result


def read_plugin(path):
    return normalize([json.loads(Path(path).read_text('utf-8-sig'))])[0]


def fingerprint(plugins):
    return hashlib.sha256(json.dumps(plugins, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf8')).hexdigest()


def pool_overrides(plugins, banned_cards=()):
    values = {op['card_id']: op['copies'] for plugin in plugins for op in plugin['operations'] if op['type']=='card_pool_copies'}
    if set(values).intersection(banned_cards):
        raise ValueError('Pool intervention conflicts with banned cards')
    return values
