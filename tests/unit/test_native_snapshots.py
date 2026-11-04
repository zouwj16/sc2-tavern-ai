"""Snapshot graph isolation and stable, strictly validated JSON wire data."""
import copy
from dataclasses import dataclass
from enum import IntEnum
import json
import unittest

from sc2shop.native.snapshot_copy import clone_state
from sc2shop.native.state import CardRules, TargetKind, Unit
from sc2shop.rl.native_snapshot import decode, encode


class NativeSnapshotTests(unittest.TestCase):
    def test_deep_graph_raises_recursion_error_without_corrupting_next_clone(self):
        import sys
        value = []
        for _ in range(sys.getrecursionlimit() * 2):
            value = [value]
        with self.assertRaises(RecursionError):
            clone_state(value)
        self.assertEqual(clone_state({'next': [1, 2]}), {'next': [1, 2]})

    def test_scalar_lists_are_copied_and_shared_references_remain_shared(self):
        for size in (0, 1, 31, 32, 2000):
            with self.subTest(size=size):
                values = list(range(size)) + [None, True, 1.5, 'text', b'bytes']
                source = {'first': values, 'second': values}
                actual = clone_state(source)
                self.assertEqual(actual, copy.deepcopy(source))
                self.assertIs(actual['first'], actual['second'])
                self.assertIsNot(actual['first'], values)
                actual['first'].append('new')
                self.assertNotIn('new', values)

    def test_long_list_with_late_mutable_member_never_uses_shallow_copy(self):
        nested = {'value': []}
        source = list(range(2000)) + [nested, nested]
        actual = clone_state(source)
        self.assertEqual(actual, copy.deepcopy(source))
        self.assertIs(actual[-1], actual[-2])
        actual[-1]['value'].append(1)
        self.assertEqual(nested, {'value': []})

    def test_tuple_cycles_records_and_extension_fields_preserve_one_graph(self):
        loop = []
        unit = Unit('Marine')
        rules = CardRules(17, (unit, loop))
        object.__setattr__(rules, 'extension', {'unit': unit})
        pair = (rules, loop, unit)
        loop.append(pair)
        unit.extension = {'parent': pair}
        actual = clone_state({'pair': pair, 'again': pair, 'rules': rules})
        result = actual['pair']
        self.assertIs(result, actual['again'])
        self.assertIs(result, result[1][0])
        self.assertIs(result, result[2].extension['parent'])
        self.assertIs(result[0], actual['rules'])
        self.assertIs(result[2], result[0].variant[0])
        self.assertIs(result[2], result[0].extension['unit'])
        self.assertIs(result[1], result[0].variant[1])
        self.assertIsNot(result[2], unit)
        result[2].phantom = True
        self.assertFalse(unit.phantom)
        immutable = (1, 'two', (False, None))
        self.assertIs(clone_state(immutable), immutable)

    def test_builtin_subclasses_keep_their_deepcopy_protocols(self):
        class CustomInt(int):
            def __deepcopy__(self, memo):
                return ['copied int']
        class CustomList(list):
            def __deepcopy__(self, memo):
                return ['copied list']
        class CustomTuple(tuple):
            def __deepcopy__(self, memo):
                return ['copied tuple']
        value = ([CustomInt(3)] * 40, CustomList([1]), CustomTuple([2]))
        self.assertEqual(clone_state(value), copy.deepcopy(value))

    def test_unit_dictionary_alias_and_scalar_dictionary_fallback(self):
        unit = Unit('Marine')
        for source in ([unit, unit.__dict__], [unit.__dict__, unit]):
            result = clone_state(source)
            record, fields = (result if isinstance(result[0], Unit) else result[::-1])
            self.assertIs(record.__dict__, fields)
            self.assertIsNot(fields, unit.__dict__)
            record.phantom = True
            self.assertFalse(unit.phantom)
        counters = {str(i): i for i in range(300)}
        self.assertEqual(clone_state(counters), counters)
        counters['nested'] = []
        actual = clone_state(counters)
        actual['nested'].append(1)
        self.assertEqual(counters['nested'], [])
        unit.extension = counters
        cloned = clone_state(unit)
        cloned.extension['nested'].append(2)
        self.assertEqual(unit.extension['nested'], [])

    def test_wire_tags_field_order_and_json_roundtrip_are_stable(self):
        value = [Unit('Marine', True), CardRules(17, ('x',)), TargetKind.NARUD,
                 {1: (False, None, 1.5), 'set': {3, 1}}]
        expected = [
            {'record': 'Unit', 'fields': {'type': 'Marine', 'phantom': True}},
            {'record': 'CardRules', 'fields': {'template': 17, 'variant': {'tuple': ['x']}}},
            {'enum': 'TargetKind', 'value': 'narud'},
            {'mapping': [[1, {'tuple': [False, None, 1.5]}], ['set', {'set': [1, 3]}]]},
        ]
        actual = encode(value)
        self.assertEqual(json.dumps(actual), json.dumps(expected))
        restored = decode(json.loads(json.dumps(actual)))
        self.assertEqual(restored, value)
        restored[0].type = 'Changed'
        self.assertEqual(value[0].type, 'Marine')

    def test_unknown_records_enums_and_values_are_rejected(self):
        @dataclass
        class FakeUnit:
            type: str
            phantom: bool = False
        FakeUnit.__name__ = 'Unit'
        class ForeignEnum(IntEnum):
            VALUE = 1
        for value in (FakeUnit('Marine'), ForeignEnum.VALUE, object(), b'bytes'):
            with self.subTest(value=type(value).__name__), self.assertRaises(ValueError):
                encode(value)
        for value in ({'record': 'Unknown', 'fields': {}},
                      {'record': 'Unit', 'fields': {'type': 'Marine'}},
                      {'record': 'Unit', 'fields': {'type': 'Marine', 'phantom': False, 'extra': 0}},
                      {'enum': 'Unknown', 'value': 'narud'},
                      {'enum': 'TargetKind', 'value': 'unknown'},
                      {'mapping': [[1, 'first'], [1, 'second']]},
                      {'tuple': [], 'extra': []}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                decode(value)

    def test_decode_depth_and_node_limits_include_scalar_fast_path(self):
        value = 1
        for _ in range(64):
            value = [value]
        self.assertEqual(decode(value), value)
        with self.assertRaisesRegex(ValueError, 'bounds'):
            decode([value])
        self.assertEqual(len(decode([0] * 249999)), 249999)
        with self.assertRaisesRegex(ValueError, 'bounds'):
            decode([0] * 250000)


if __name__ == '__main__':
    unittest.main()
