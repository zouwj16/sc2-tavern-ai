"""Version required custom map text in Git; assemble external runtime data.

Packed maps, media, Blizzard data, installed packages and virtual environments
remain outside Git. Original rule bytes are preserved and hashed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sc2shop.paths import REQUIRED_DATA

SELECTED = re.compile(r'^(MapScript\.galaxy|DocumentInfo|Base\.SC2Data/(GameData\.xml|GameData/[^/]+\.xml)|zhCN\.SC2Data/LocalizedData/[^/]+\.txt)$')
CJK_HEX = re.compile(r'(?:[Ee][0-9A-Fa-f][89AaBb][0-9A-Fa-f][89AaBb][0-9A-Fa-f])+')
TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/|\b[A-Za-z_][A-Za-z_0-9]*\b')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbols_for(source):
    symbols = {}
    for match in TOKENS.finditer(source):
        name = match.group()
        if name.startswith(('"', '//', '/*', 'auto')):
            continue
        def decode(encoded):
            try:
                return bytes.fromhex(encoded.group()).decode('utf-8')
            except UnicodeDecodeError:
                return encoded.group()
        readable = CJK_HEX.sub(decode, name)
        if readable != name:
            symbols[name] = readable
    return symbols


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def register(map_path, version, output, lock, python_version, repo=REPO):
    import mpyq
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', version):
        raise ValueError('Use a version label such as v1.3.5.11')
    map_path, lock = map_path.resolve(), lock.resolve()
    if not map_path.is_file() or map_path.suffix.lower() != '.sc2map':
        raise ValueError('Input must be a packed .SC2Map file')
    lock_relative = lock.relative_to(repo.resolve()).as_posix()
    folder = output.resolve()/version
    folder.mkdir(parents=True, exist_ok=False)
    archive = mpyq.MPQArchive(str(map_path))
    entries = []
    try:
        for raw_name in archive.files:
            name = raw_name.decode('utf-8').replace('\\', '/')
            if not SELECTED.fullmatch(name):
                continue
            data = archive.read_file(raw_name)
            if data is None:
                raise ValueError('Listed rule file unreadable: '+name)
            # Validate structural inputs before claiming an extraction succeeded.
            if name.endswith('.xml') or name == 'DocumentInfo':
                ET.fromstring(data)
            target = folder/'extracted'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            entries.append({'path': 'extracted/'+name, 'bytes': len(data), 'sha256': sha(target)})
    finally:
        archive.file.close()
    source = (folder/'extracted/MapScript.galaxy').read_text(encoding='utf-8-sig')
    symbols = folder/'analysis/symbols.json'
    symbols.parent.mkdir()
    write_json(symbols, symbols_for(source))
    entries.append({'path': 'analysis/symbols.json', 'bytes': symbols.stat().st_size, 'sha256': sha(symbols)})
    selected = {entry['path'] for entry in entries}
    missing = [name for name in REQUIRED_DATA if not name.startswith('dependencies/') and name not in selected]
    if missing:
        raise ValueError('Required custom rules missing: '+', '.join(missing))
    manifest = {'format_version': 1, 'version': version, 'map_file_name': map_path.name, 'map_sha256': sha(map_path), 'payload_sha256': hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest(), 'files': entries, 'software_profile': {'python_version': python_version, 'requirements': lock_relative, 'requirements_sha256': sha(lock)}, 'required_external_data': [p for p in REQUIRED_DATA if p.startswith('dependencies/')], 'map_runtime_equivalence': 'not_tested', 'training_ready': False, 'note': 'Custom rule text only. Official rules and declared mod dependencies must be prepared separately; this is not a playable map.'}
    write_json(folder/'manifest.json', manifest)
    return folder, manifest


def verify(folder, repo=REPO):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    failures = []
    for entry in manifest['files']:
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe path in rule manifest')
        path = folder/relative
        if not path.is_file() or sha(path) != entry['sha256']:
            failures.append(entry['path'])
    identity = hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest()
    if identity != manifest['payload_sha256']:
        failures.append('manifest payload identity')
    profile = manifest['software_profile']
    lock = repo/profile['requirements']
    if not lock.is_file() or sha(lock) != profile['requirements_sha256']:
        failures.append('dependency lock changed')
    return {'version': manifest['version'], 'integrity_ok': not failures, 'failures': failures, 'map_runtime_equivalence': manifest['map_runtime_equivalence'], 'training_ready': False}, manifest


def assemble(folder, output, dependencies, repo=REPO):
    validation, manifest = verify(folder, repo)
    if not validation['integrity_ok']:
        raise ValueError('Rule bundle failed verification: '+str(validation['failures']))
    dependencies = dependencies.resolve()
    missing = [name for name in manifest['required_external_data'] if not (dependencies/Path(name).relative_to('dependencies')).is_file()]
    if missing:
        raise ValueError('Missing external game data (requirements cannot install it): '+', '.join(missing))
    output = output.resolve()
    if output == repo.resolve() or repo.resolve() in output.parents:
        raise ValueError('Generated runtime stays outside the code repository')
    if dependencies == output or dependencies in output.parents or output in dependencies.parents:
        raise ValueError('Dependencies and output must not overlap')
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for part, source in [('extracted', folder/'extracted'), ('analysis', folder/'analysis'), ('dependencies', dependencies)]:
        for path in sorted(source.rglob('*')):
            if path.is_symlink():
                raise ValueError('Runtime assembly does not follow symbolic links')
            if not path.is_file():
                continue
            relative = Path(part)/path.relative_to(source)
            target = output/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(path), str(target))
            if sha(path) != sha(target):
                raise ValueError('Copied runtime content changed')
            records.append({'path': relative.as_posix(), 'sha256': sha(target)})
    write_json(output/'runtime_version.json', {'version': manifest['version'], 'map_sha256': manifest['map_sha256'], 'rules_payload_sha256': manifest['payload_sha256'], 'software_profile': manifest['software_profile'], 'files': records, 'map_runtime_equivalence': 'not_tested'})
    return {'version': manifest['version'], 'output': str(output), 'data_status': 'present_unvalidated', 'training_ready': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    create = commands.add_parser('register')
    create.add_argument('--map', type=Path, required=True)
    create.add_argument('--version', required=True)
    create.add_argument('--output', type=Path, default=REPO/'rules/versions')
    create.add_argument('--lock', type=Path, required=True)
    create.add_argument('--python-version', required=True)
    check = commands.add_parser('check')
    check.add_argument('rules', type=Path)
    prepare = commands.add_parser('assemble')
    prepare.add_argument('rules', type=Path)
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--dependencies-root', type=Path, required=True, help='Directory containing official/ and any custom mods')
    a = p.parse_args()
    if a.command == 'register':
        folder, _ = register(a.map, a.version, a.output, a.lock, a.python_version)
        result, _ = verify(folder)
        result['directory'] = str(folder)
    elif a.command == 'check':
        result, _ = verify(a.rules.resolve())
    else:
        result = assemble(a.rules.resolve(), a.output, a.dependencies_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get('integrity_ok', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
