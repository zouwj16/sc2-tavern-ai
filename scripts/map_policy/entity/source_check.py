"""Check new Galaxy component declarations before invoking the game compiler."""
import re


def declared_calls(source):
    clean=re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/',lambda m:' '*len(m[0]),source)
    known=set()
    for match in re.finditer(r'\b(N5\w+)\s*\(',clean):
        prefix=clean[max(0,match.start()-20):match.start()]
        if re.search(r'\b(?:void|bool|int|fixed|string|text)\s+$',prefix):
            known.add(match[1])
        elif match[1] not in known:
            line=source.count('\n',0,match.start())+1
            raise ValueError(f'Galaxy call precedes its declaration: {match[1]} at line {line}')
