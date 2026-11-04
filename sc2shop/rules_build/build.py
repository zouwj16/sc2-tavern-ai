"""Build a rule bundle from a user-supplied map.

Extraction and assembly are delegated to the existing data tools so there is
one implementation of each step.  This module only enforces the supported-map
contract and the order of operations.
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .supported import MapEntry, require

ROOT = Path(__file__).resolve().parents[2]


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class BuildPlan:
    entry: MapEntry
    map_path: Path
    output: Path
    commands: Tuple[Tuple[str, ...], ...]

    def to_dict(self):
        return dict(version=self.entry.version, map_sha256=self.entry.map_sha256,
                    rules_fingerprint=self.entry.rules_fingerprint,
                    output=str(self.output),
                    commands=[list(command) for command in self.commands])


def plan(map_path: Path, output: Path, rules_dir: Path,
         dependencies_root: Path, version: Optional[str] = None) -> BuildPlan:
    map_path, output = Path(map_path).resolve(), Path(output).resolve()
    rules_dir, dependencies_root = Path(rules_dir).resolve(), Path(dependencies_root).resolve()
    entry = require(map_path, version)
    if not rules_dir.is_dir():
        raise BuildError('Registered rules directory does not exist: ' + str(rules_dir))
    if not dependencies_root.is_dir():
        raise BuildError('Dependencies root does not exist: ' + str(dependencies_root))
    commands = (
        (sys.executable, str(ROOT/'scripts/data/extract_map.py'), str(map_path),
         '--output', str(output/'extracted')),
        (sys.executable, str(ROOT/'scripts/data/map_rules.py'), 'assemble', str(rules_dir),
         '--output', str(output), '--dependencies-root', str(dependencies_root)),
    )
    return BuildPlan(entry, map_path, output, commands)


def build(map_path: Path, output: Path, rules_dir: Path, dependencies_root: Path,
          version: Optional[str] = None) -> BuildPlan:
    value = plan(map_path, output, rules_dir, dependencies_root, version)
    for command in value.commands:
        subprocess.run(list(command), check=True)
    return value


def verify(map_path: Path, version: Optional[str] = None) -> MapEntry:
    return require(map_path, version)
