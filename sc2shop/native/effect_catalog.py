"""Static, compositional effect descriptions for the structured-v3 policy.

Structured-v2 identifies an effect only by its template number, so cards share
no learned meaning. The map's rule strings are a small DSL, e.g.
``Normal_WhenEnter_True_CloseLeft.Any.-1.-1_RunTrigger.gt$<hex>$<hex>``:
trigger, filter, target, numbers and action are reusable across cards. Trigger
names are hex-encoded UTF-8 function names; they are decoded into characters
(shared vocabulary) and also kept as one opaque token.

The catalog is versioned static data placed in the schema (and its hash). It is
read from template definitions only, never from live game state.
"""
import re

from .state import Card

TOKEN = re.compile(r'gt\$(?:[0-9A-F]{2})+(?:\$(?:[0-9A-F]{2})+)*|[A-Za-z]+|[-+]?\d+(?:\.\d+)?|[^\sA-Za-z0-9_]')
CAMEL = re.compile(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+')
NUMBER = re.compile(r'[-+]?\d+(?:\.\d+)?')
SPECIAL = ('<pad>', '<empty>', '<num>', '<trigger>', '</trigger>')


def _decode(segment):
    try:
        return bytes.fromhex(segment).decode('utf8')
    except ValueError:
        return None


def _word(word):
    """Whole word, then its CamelCase parts (AuraArtanis -> Aura, Artanis)."""
    parts = CAMEL.findall(word)
    return [('word:' + word, 0.)] + ([('part:' + p.lower(), 0.) for p in parts] if len(parts) > 1 else [])


def tokenize(text):
    """Return [(token, value)]; numbers become ('<num>', value)."""
    result = []
    for token in TOKEN.findall(text or ''):
        if token.startswith('gt$'):
            result.append(('<trigger>', 0.))
            result.append(('trigger:' + token[3:], 0.))
            for segment in token[3:].split('$'):
                name = _decode(segment)
                if name is None:
                    continue
                for part in TOKEN.findall(name):
                    if NUMBER.fullmatch(part):
                        result.append(('<num>', float(part)))
                    elif re.fullmatch(r'[A-Za-z]+', part):
                        result.extend(_word(part))
                    else:
                        result.extend(('char:' + ch, 0.) for ch in part)
            result.append(('</trigger>', 0.))
        elif NUMBER.fullmatch(token):
            result.append(('<num>', float(token)))
        elif token.isalpha() and token.isascii():
            result.extend(_word(token))
        else:
            result.append(('char:' + token, 0.))
    return result or [('<empty>', 0.)]


def build(rules):
    """Catalog indexed by template id; entry 0 (no template) is '<empty>'."""
    texts = {tid: tokenize(Card.from_template(t).effect_text) for tid, t in rules.templates.items()}
    vocabulary = list(SPECIAL) + sorted({tok for seq in texts.values() for tok, _ in seq} - set(SPECIAL))
    index = {tok: i for i, tok in enumerate(vocabulary)}
    size = max(rules.templates) + 1
    templates = [[[index[tok], value] for tok, value in texts.get(tid, [('<empty>', 0.)])]
                 for tid in range(size)]
    return dict(format='rule-dsl-tokens-v1', vocabulary=vocabulary, templates=templates)
