"""Map-local catalog lookup and explicit taint for missing dependency values."""
from pathlib import Path
import copy
import hashlib
import xml.etree.ElementTree as ET

from .galaxy import GalaxyError


class MissingDependency(GalaxyError):
    pass


class MissingValue:
    """May be stored in metadata; cannot silently influence a decision."""
    def __init__(self, reason): self.reason = reason
    def fail(self,*args): raise MissingDependency(self.reason)
    def propagate(self,other):
        return MissingValue(self.reason + ('; '+other.reason if isinstance(other,MissingValue) and other.reason!=self.reason else ''))
    __add__=__radd__=__sub__=__rsub__=__mul__=__rmul__=__truediv__=__rtruediv__=propagate
    __lt__=__le__=__gt__=__ge__=__eq__=__ne__=__bool__=__int__=__float__=__trunc__=fail
    def __repr__(self): return 'MissingValue('+self.reason+')'


class Catalog:
    def __init__(self,root):
        self.units, self.missing, self.defaults = {}, set(), {}
        self.actors = {}
        self.abilities = {}
        self._field_cache = {}
        self._array_cache = {}
        root=Path(root)
        # Lowest priority first. Map-local overrides are always last.
        self.layers=['mods/core.sc2mod','mods/liberty.sc2mod','campaigns/liberty.sc2campaign',
                     'mods/swarm.sc2mod','campaigns/swarm.sc2campaign','mods/void.sc2mod',
                     'campaigns/void.sc2campaign','mods/libertymulti.sc2mod',
                     'mods/swarmmulti.sc2mod','mods/voidmulti.sc2mod']
        paths=[]
        for layer in self.layers:
            paths.extend(self.layer_files(root/'dependencies/official'/layer/'base.sc2data'))
        paths.extend(self.layer_files(root/'dependencies/成就/Base.SC2Data'))
        paths.extend(self.layer_files(root/'extracted/Base.SC2Data'))
        self.complete_base=(root/'dependencies/official/mods/liberty.sc2mod/base.sc2data/gamedata/unitdata.xml').exists()
        digest = hashlib.sha256()
        for path in paths:
            raw = path.read_bytes()
            digest.update(str(path.relative_to(root)).replace('\\','/').encode('utf8')); digest.update(raw)
            for elem in ET.fromstring(raw):
                if elem.tag.startswith('CUnit') and elem.get('id'):
                    self.units.setdefault(elem.get('id'),[]).append(elem)
                elif elem.tag.startswith('CUnit') and elem.get('default') == '1':
                    self.defaults.setdefault(elem.tag, []).append(elem)
                elif elem.tag.startswith('CActor') and elem.get('id'):
                    self.actors.setdefault(elem.get('id'), []).append(elem)
                elif elem.tag.startswith('CAbil') and elem.get('id'):
                    self.abilities.setdefault(elem.get('id'), []).append(elem)
        self.fingerprint = digest.hexdigest()

    def clone(self):
        """Share immutable catalog data for training resets; isolate diagnostics."""
        other = object.__new__(Catalog)
        other.__dict__ = self.__dict__.copy()
        other.missing = set()
        return other

    def actor_icon(self, actor, seen=None):
        seen = set() if seen is None else seen
        if actor in seen: raise MissingDependency('Cyclic actor inheritance: '+actor)
        seen.add(actor)
        records = self.actors.get(actor, [])
        for record in reversed(records):
            node = record.find('UnitIcon')
            if node is not None and node.get('value') is not None: return node.get('value')
        parent = next((r.get('parent') for r in reversed(records) if r.get('parent')), None)
        return self.actor_icon(parent, seen) if parent else ''

    @staticmethod
    def layer_files(base):
        files={str(p.relative_to(base)).replace('\\','/').lower():p for p in base.glob('**/*.xml') if p.parent.name.lower()=='gamedata'}
        includes=base/'GameData.xml'
        ordered=[]
        if includes.exists():
            for node in ET.parse(includes).getroot().findall('Catalog'):
                key=node.get('path','').replace('\\','/').lower()
                if key not in files:raise MissingDependency('Missing catalog include: '+str(base/key))
                ordered.append(files.pop(key))
        return sorted(files.values())+ordered

    def field(self,unit,tag,index=None,seen=None):
        if seen is None:
            key = (unit, tag, index)
            if key not in self._field_cache:
                self._field_cache[key] = self.field(unit, tag, index, set())
            return self._field_cache[key]
        seen=set() if seen is None else seen
        if unit in seen: raise MissingDependency('Cyclic unit inheritance: '+unit)
        seen.add(unit)
        records=self.units.get(unit,[])
        for record in reversed(records):
            for node in reversed(record.findall(tag)):
                if (index is None or node.get('index')==index) and node.get('value') is not None:
                    return node.get('value')
        parent=next((r.get('parent') for r in reversed(records) if r.get('parent')),None)
        if parent:return self.field(parent,tag,index,seen)
        if records:
            classes = list(dict.fromkeys([r.tag for r in reversed(records)] + ['CUnit']))
            for cls in classes:
                for record in reversed(self.defaults.get(cls, [])):
                    for node in reversed(record.findall(tag)):
                        if (index is None or node.get('index') == index) and node.get('value') is not None:
                            return node.get('value')
        return None

    def cost(self, unit, resource):
        value=self.field(unit,'CostResource',resource)
        if value is not None:return float(value)
        if self.complete_base and unit in self.units:return 0.0
        reason='Missing inherited Unit/{}/CostResource[{}]; supply dependency catalog'.format(unit,resource)
        self.missing.add(reason)
        return MissingValue(reason)

    def array(self, entries, entry, field, seen=None):
        if seen is None:
            key = (id(entries), entry, field)
            if key not in self._array_cache:
                self._array_cache[key] = self.array(entries, entry, field, set())
            return self._array_cache[key]
        seen = set() if seen is None else seen
        if entry in seen: raise MissingDependency('Cyclic catalog inheritance: '+entry)
        if entry not in entries: raise MissingDependency('Unknown catalog entry: '+entry)
        seen.add(entry)
        records = entries[entry]
        parent = next((r.get('parent') for r in reversed(records) if r.get('parent')), None)
        values = self.array(entries, parent, field, seen) if parent else []
        values = list(values)
        for record in records:
            implicit = 0
            for node in record.findall(field):
                index = int(node.get('index', implicit)); implicit = index+1
                while len(values) <= index: values.append(None)
                if node.get('removed') == '1': values[index] = None
                elif values[index] is None: values[index] = copy.deepcopy(node)
                else:
                    merged = copy.deepcopy(values[index])
                    merged.attrib.update(node.attrib)
                    for child in node:
                        previous = next((old for old in merged if old.tag == child.tag and old.get('index') == child.get('index')), None)
                        if previous is not None: merged.remove(previous)
                        merged.append(copy.deepcopy(child))
                    values[index] = merged
        return values

    def attribute(self,unit,attribute):
        if not unit:return False
        value=self.field(unit,'Attributes',attribute)
        if value is not None:return value=='1'
        if self.complete_base and unit in self.units:return False
        raise MissingDependency('Missing unit attribute: {}/{}'.format(unit,attribute))
