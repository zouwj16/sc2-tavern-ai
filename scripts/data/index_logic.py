"""Build a searchable reading copy and definition index; not executable Galaxy."""
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sc2shop.paths import resolve_data_root

DATA_ROOT = resolve_data_root()
ROOT = DATA_ROOT/'extracted'
OUT = DATA_ROOT/'analysis'
OUT.mkdir(exist_ok=True)
source = (ROOT / 'MapScript.galaxy').read_text(encoding='utf-8-sig')
# Each encoded CJK character consists of three UTF-8 bytes. Only replace
# identifier tokens, never strings or comments. Preserve all line numbers.
cjk_hex = re.compile(r'(?:[Ee][0-9A-Fa-f][89AaBb][0-9A-Fa-f][89AaBb][0-9A-Fa-f])+')
tokens = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/|\b[A-Za-z_][A-Za-z_0-9]*\b')
symbols = {}


def decode_name(name):
    def replace(m):
        try:
            return bytes.fromhex(m.group()).decode('utf-8')
        except UnicodeDecodeError:
            return m.group()
    return cjk_hex.sub(replace, name)


def replace_token(m):
    old = m.group()
    if old.startswith(('"', '//', '/*', 'auto')):
        return old
    new = decode_name(old)
    if new != old:
        symbols[old] = new
    return new


readable = tokens.sub(replace_token, source)
(OUT / 'MapScript.readable.galaxy').write_text(readable, encoding='utf-8')
(OUT / 'symbols.json').write_text(json.dumps(symbols, ensure_ascii=False, indent=2), encoding='utf-8')
definition = re.compile(r'^([A-Za-z_][\w]*(?:\[[^\]\n]+\])?)\s+([A-Za-z_][A-Za-z_0-9]*)\s*\(([^\n]*)\)\s*\{', re.M)
functions = []
for m in definition.finditer(source):
    functions.append({'line': source.count('\n', 0, m.start())+1, 'name': m[2], 'readable_name': decode_name(m[2]), 'return_type': m[1], 'parameters': decode_name(m[3])})
(OUT / 'functions.json').write_text(json.dumps(functions, ensure_ascii=False, indent=2), encoding='utf-8')
(OUT / 'functions.tsv').write_text('line\tname\treadable_name\n' + ''.join('{}\t{}\t{}\n'.format(f['line'], f['name'], f['readable_name']) for f in functions), encoding='utf-8-sig')
catalogs = {}
for path in sorted((ROOT / 'Base.SC2Data' / 'GameData').glob('*.xml')):
    tree = ET.parse(path)
    counts = {}
    for child in tree.getroot():
        counts[child.tag] = counts.get(child.tag, 0)+1
    catalogs[path.name] = counts
(OUT / 'catalog_counts.json').write_text(json.dumps(catalogs, ensure_ascii=False, indent=2), encoding='utf-8')
print('Source lines:', len(source.splitlines()), 'Function definitions:', len(functions), 'Decoded identifiers:', len(symbols))
print('Readable copy preserves line count:', len(source.splitlines()) == len(readable.splitlines()))
