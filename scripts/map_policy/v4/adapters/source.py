"""Small source queries; reject ambiguous hooks instead of fuzzy patching."""
import hashlib
import json
import re


def block_end(source, opening):
    """Locate a real closing brace, including generated unindented inner blocks."""
    depth=0
    token=re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/|[{}]')
    for match in token.finditer(source,opening):
        if match[0]=='{':depth+=1
        elif match[0]=='}':
            depth-=1
            if depth==0:return match.end()
    raise ValueError('Unclosed Galaxy function body')


def functions(source):
    """Physical declarations, keeping offsets so independent edits cannot drift."""
    result = {}
    for match in re.finditer(r'^(?:void|bool|int|fixed|string|text) (\w+) \([^;\n]*\) \{', source, re.M):
        end = block_end(source, match.end()-1)
        result[match[1]] = (match.start(), end, source[match.start():end])
    return result


def transform_calls(source, name, transform):
    """Rewrite real calls only, respecting nested arguments and quoted strings."""
    pattern = re.compile(r'"(?:\\.|[^"\\])*"|\b'+re.escape(name)+r'\s*\(')
    edits = []
    cursor = 0
    while True:
        match = pattern.search(source, cursor)
        if not match:
            break
        if match[0].startswith('"'):
            cursor = match.end()
            continue
        begin = match.end()
        depth, quote, escaped = 1, False, False
        args, start = [], begin
        i = begin
        while i < len(source) and depth:
            ch = source[i]
            if quote:
                if escaped: escaped = False
                elif ch == '\\': escaped = True
                elif ch == '"': quote = False
            elif ch == '"': quote = True
            elif ch == '(': depth += 1
            elif ch == ')': depth -= 1
            elif ch == ',' and depth == 1:
                args.append(source[start:i].strip()); start = i+1
            i += 1
        if depth:
            raise ValueError('Unbalanced Galaxy call: '+name)
        args.append(source[start:i-1].strip())
        args = [transform_calls(arg,name,transform) for arg in args]
        edits.append((match.start(), i, transform(args)))
        cursor = i
    for start, end, replacement in reversed(edits):
        source = source[:start]+replacement+source[end:]
    return source


def function_body(source, physical):
    match = re.search(r'^(?:void|bool|int|fixed|string|text) '+re.escape(physical)+r' \([^;\n]*\) \{', source, re.M)
    if not match:
        raise ValueError('Missing function: ' + physical)
    end = block_end(source, match.end()-1)
    return match.start(), end, source[match.start():end]


def resolve_identifiers(code, symbols, source):
    inverse = {value: key for key, value in symbols.items()}
    names = sorted((name for name in inverse if name in code), key=len, reverse=True)
    pattern = re.compile(r'"(?:\\.|[^"\\])*"|(?<!\w)(?:'+'|'.join(re.escape(name) for name in names)+r')(?!\w)')
    code = pattern.sub(lambda m: m[0] if m[0].startswith('"') else inverse.get(m[0], m[0]), code)
    needed = set(re.findall(r'\b(?:gf|gv|gs|ge|gt|lv)_\w+', re.sub(r'"(?:\\.|[^"\\])*"', '""', code)))
    available = set(re.findall(r'\b(?:gf|gv|gs|ge|gt|lv)_\w+', source))
    if needed - available:
        raise ValueError('Adapter references missing symbols: ' + ', '.join(sorted(needed - available)))
    return code


def hook_function(source, physical, insertion, at_end=False):
    start, end, body = function_body(source, physical)
    if at_end:
        body = body[:-1] + insertion + '\n}'
    else:
        marker = '    // Implementation'
        if marker not in body:
            raise ValueError('Expected implementation marker: ' + physical)
        body = body.replace(marker, marker + '\n' + insertion, 1)
    return source[:start] + body + source[end:]


def validate_public_calls(source):
    """Galaxy requires prototypes before calls; the offline VM does not.

    Check the deployment namespace in the final include-expanded source so a
    host-interpreter success cannot hide an engine compilation failure.
    """
    source = re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"','',source)
    declared = set()
    for line_number,line in enumerate(source.splitlines(),1):
        declared.update(re.findall(r'\b(?:void|bool|int|fixed|string|trigger|text)\s+(N4\w+)\s*\(',line))
        for call in re.findall(r'\b(N4\w+)\s*\(',line):
            if call not in declared:
                raise ValueError(f'Deployment function used before declaration: {call} at line {line_number}')
