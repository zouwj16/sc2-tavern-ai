"""Public version names; model identity remains in the release manifest."""
from pathlib import Path
import re
import struct


def mod_filename(version, channel='production'):
    if not re.fullmatch(r'(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)', version):
        raise ValueError('Mod version must be major.minor, for example 1.0 or 1.2')
    if channel not in ('production', 'test'):
        raise ValueError('Mod channel must be production or test')
    return f'SC2NN-{"Test63-" if channel == "test" else ""}V{version}.SC2Mod'


def display_header(raw, title):
    """Update length-prefixed native v8 localized names, retaining other fields."""
    if raw[:8] != b'H2CS\x08\0\0\0':
        raise ValueError('Unsupported DocumentHeader')
    cursor = 48
    for _ in range(struct.unpack_from('<I', raw, 44)[0]):
        cursor = raw.index(b'\0', cursor) + 1
    count = struct.unpack_from('<I', raw, cursor)[0]
    cursor += 4
    result = bytearray(raw[:cursor])
    changed = 0
    for _ in range(count):
        start = cursor
        key_size = struct.unpack_from('<H', raw, cursor)[0]
        cursor += 2
        key = raw[cursor:cursor + key_size]
        cursor += key_size + 4  # Four-byte locale identifier.
        size_pos = cursor
        value_size = struct.unpack_from('<H', raw, cursor)[0]
        cursor += 2
        value = raw[cursor:cursor + value_size]
        cursor += value_size
        if key == b'DocInfo/Name':
            value = title.encode('utf8')
            changed += 1
        result += raw[start:size_pos] + struct.pack('<H', len(value)) + value
    if cursor != len(raw) or not changed:
        raise ValueError('Incomplete DocumentHeader localized-name table')
    return bytes(result)


def name_pair(map_dev, mod_dev, filename, *, dependency_id=None, new_publication=False):
    """Set the Mod display title and both native map dependency copies."""
    if not re.fullmatch(r'SC2NN-(?:Test63-)?V(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.SC2Mod', filename):
        raise ValueError('Expected a short versioned Mod filename')
    testing=filename.startswith('SC2NN-Test63-')
    if new_publication and dependency_id is not None:
        raise ValueError('A new Mod publication cannot bind an existing Battle.net dependency')
    if dependency_id is None and not testing and not new_publication:dependency_id=188608
    if dependency_id is not None and (type(dependency_id) is not int or dependency_id<=0):
        raise ValueError('Battle.net dependency ID must be a positive integer')
    if testing and dependency_id==188608:
        raise ValueError('Test Mod must never use the production dependency ID 188608')
    map_dev, mod_dev = Path(map_dev), Path(mod_dev)
    title = filename.removesuffix('.SC2Mod')
    changes = {}
    for locale in ('enUS', 'zhCN'):
        path = mod_dev / f'{locale}.SC2Data/LocalizedData/GameStrings.txt'
        original = path.read_bytes()
        updated, count = re.subn(rb'(?m)^DocInfo/Name=[^\r\n]*',
                                 b'DocInfo/Name=' + title.encode(), original)
        if count != 1:
            raise ValueError('Expected one Mod title: ' + str(path))
        changes[path] = updated
    path = mod_dev / 'DocumentHeader'
    changes[path] = display_header(path.read_bytes(), title)
    pattern = rb'(?:bnet:SC2NN[^<\x00]*?/[0-9.]+/[0-9]+,)?file:Mods[\\/]SC2NN[^<\x00]*?\.SC2Mod'
    dependency='file:Mods\\'+filename
    if dependency_id is not None:
        dependency=f'bnet:{title}/0.0/{dependency_id},'+dependency
    for name in ('DocumentInfo', 'DocumentHeader'):
        path = map_dev / name
        updated, count = re.subn(pattern, lambda m: dependency.encode(), path.read_bytes())
        if count != 1:
            raise ValueError('Expected one weight Mod dependency: ' + str(path))
        changes[path] = updated
    # Validate every boundary before writing any file.
    for path, updated in changes.items():
        path.write_bytes(updated)
    return dict(mod_name=filename, mod_display_name=title, battlenet_dependency_id=dependency_id,
                mod_channel='test' if testing else 'production',
                dependency=dependency, needs_battlenet_binding=dependency_id is None)
