"""Resolve bundled rule inputs or an explicitly supplied runtime directory."""
import os
from pathlib import Path


REQUIRED_DATA = (
    'extracted/MapScript.galaxy',
    'analysis/symbols.json',
    'extracted/Base.SC2Data/GameData/UnitData.xml',
    'extracted/zhCN.SC2Data/LocalizedData/GameStrings.txt',
    'dependencies/official/mods/core.sc2mod/base.sc2data/triggerlibs/natives.galaxy',
    'dependencies/official/mods/liberty.sc2mod/base.sc2data/gamedata/unitdata.xml',
)


def resolve_data_root(root=None):
    if root is not None:
        return Path(root).expanduser().resolve()
    configured = os.environ.get('SC2SHOP_DATA_ROOT')
    if configured:
        return Path(configured).expanduser().resolve()
    bundled = Path(__file__).resolve().parent/'rules'
    if (bundled/'extracted/MapScript.galaxy').is_file():
        return bundled
    project = Path(__file__).resolve().parents[1]
    if (project/'extracted/MapScript.galaxy').is_file():
        return project
    return Path.cwd().resolve()


def missing_runtime_data(root=None):
    root = resolve_data_root(root)
    return [name for name in REQUIRED_DATA if not (root/name).is_file()]


def require_runtime_data(root=None):
    root = resolve_data_root(root)
    missing = missing_runtime_data(root)
    if missing:
        raise FileNotFoundError(
            'SC2 runtime rule files are missing or incomplete. '
            'Set SC2SHOP_DATA_ROOT to your local data directory; see docs/RULE_DATA.md. '
            'Missing under {}: {}'.format(root, ', '.join(missing)))
    return root
