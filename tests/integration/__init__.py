"""Real-map tests use bundled rules or an explicitly configured rule directory."""
import unittest
from sc2shop.paths import missing_runtime_data

if missing_runtime_data():
    raise unittest.SkipTest("Local SC2 runtime data missing; see docs/RULE_DATA.md")
