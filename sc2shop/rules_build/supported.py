"""Supported map hashes and the rule bundle identity they build.

The public repository does not ship map-derived rule data.  It ships this
manifest so a locally built bundle can be checked against a known map hash and
the rules fingerprint the code was trained with.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

NAME = re.compile(r'^[A-Za-z0-9_.+-]{1,40}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
DEFAULT = Path(__file__).resolve().parents[2] / 'configs/rules/supported_maps.json'


class UnsupportedMap(ValueError):
    pass


@dataclass(frozen=True)
class MapEntry:
    version: str
    label: str
    map_sha256: str
    rules_fingerprint: str

    def __post_init__(self):
        if not NAME.fullmatch(self.version):
            raise ValueError('Invalid map version label')
        if not self.label:
            raise ValueError('Map label is required')
        for name, value in (('map_sha256', self.map_sha256),
                            ('rules_fingerprint', self.rules_fingerprint)):
            if not HEX64.fullmatch(value):
                raise ValueError(name + ' must be a lowercase SHA-256 hex digest')

    def to_dict(self):
        return dict(version=self.version, label=self.label,
                    map_sha256=self.map_sha256,
                    rules_fingerprint=self.rules_fingerprint)


def load(path: Optional[Path] = None) -> tuple:
    path = Path(path) if path is not None else DEFAULT
    value = json.loads(path.read_text('utf8'))
    if value.get('format_version') != 1:
        raise ValueError('Unsupported map manifest format')
    entries = tuple(MapEntry(**item) for item in value['maps'])
    if len({item.version for item in entries}) != len(entries):
        raise ValueError('Duplicate map versions in manifest')
    if len({item.map_sha256 for item in entries}) != len(entries):
        raise ValueError('Duplicate map hashes in manifest')
    return entries


def digest_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def find(sha256: str, entries: tuple) -> Optional[MapEntry]:
    return next((item for item in entries if item.map_sha256 == sha256), None)


def require(path: Path, version: Optional[str] = None, entries: Optional[tuple] = None) -> MapEntry:
    path = Path(path)
    if not path.is_file():
        raise UnsupportedMap('Map file does not exist: ' + str(path))
    sha256 = digest_file(path)
    entries = load() if entries is None else entries
    if version is not None:
        matches = [item for item in entries if item.version == version]
        if not matches:
            raise UnsupportedMap('Unknown map version: ' + version)
        entry = matches[0]
        if entry.map_sha256 != sha256:
            raise UnsupportedMap('Map hash does not match {}: {}'.format(version, sha256))
        return entry
    entry = find(sha256, entries)
    if entry is None:
        raise UnsupportedMap('Map is not in the supported list: ' + sha256)
    return entry
