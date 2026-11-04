"""Explicit experiment card exclusions; card rules and schema remain intact."""
import json
from pathlib import Path

# Removed from the released map; retain the template slot for model IDs.
REMOVED_CARDS = frozenset({128})


def validate_banned_cards(values, rules):
    if values is None:
        return ()
    if not isinstance(values, (list, tuple)) or any(type(i) is not int for i in values):
        raise ValueError('banned_cards must be a list of integer template IDs')
    if len(set(values)) != len(values) or any(i not in rules.templates for i in values):
        raise ValueError('Duplicate or unknown banned card template')
    return tuple(sorted(values))


def read_ban_file(path):
    from .rules import load_rules
    document = json.loads(Path(path).read_text(encoding='utf8'))
    if not isinstance(document, dict) or set(document) - {'version', 'banned_cards', 'names'}:
        raise ValueError('Invalid ban-card JSON fields')
    if type(document.get('version')) is not int or document['version'] != 1 or 'banned_cards' not in document:
        raise ValueError('Ban-card JSON requires version 1 and banned_cards')
    rules = load_rules()
    cards = validate_banned_cards(document['banned_cards'], rules)
    names = document.get('names', {})
    if not isinstance(names, dict) or any(str(i) not in {str(v) for v in cards}
                                        or name != rules.templates[int(i)].name for i, name in names.items()):
        raise ValueError('Ban-card names do not match template IDs')
    return list(cards)
