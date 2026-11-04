"""Verify a map against the supported list or print its build plan."""
import argparse
import json
from pathlib import Path
from typing import Optional

from .build import plan
from .supported import UnsupportedMap, require


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--version')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rules', type=Path, help='registered rules directory')
    parser.add_argument('--dependencies', type=Path, help='official dependency export root')
    args = parser.parse_args(argv)
    try:
        entry = require(args.map, args.version)
    except UnsupportedMap as error:
        print(json.dumps(dict(supported=False, error=str(error)), ensure_ascii=False))
        return 2
    if args.output and args.rules and args.dependencies:
        value = plan(args.map, args.output, args.rules, args.dependencies, args.version)
        print(json.dumps(value.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(dict(supported=True, version=entry.version,
                              map_sha256=entry.map_sha256,
                              rules_fingerprint=entry.rules_fingerprint), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
