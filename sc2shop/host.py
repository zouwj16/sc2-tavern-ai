"""Deterministic headless native adapters. No unknown native is silently ignored."""
import math
import random
import re
from collections import Counter
from pathlib import Path

from .galaxy import GalaxyError, Parser, UnsupportedNative, tokenize
from .catalog import Catalog
from .transaction import setitem,popitem,touch_list


class Trigger:
    def __init__(self, name):
        self.name, self.enabled = name, True


class Host:
    def __init__(self, root, seed=0, catalog=None):
        self.root = Path(root)
        self.rng = random.Random(seed)
        self.vm = None
        self.data, self.text_tokens, self.strings = {}, {}, {}
        self.handles = {'last_unit':None,'last_group':[],'units':[]}
        self.events = {}
        self.native_calls, self.ignored = Counter(), Counter()
        self.constants = {'c_invalidDialogControlId': -1, 'c_invalidDialogId': -1,
                          'c_textTagNone': -1, 'c_stringCase': True, 'c_stringNoCase': False,
                          'c_stringAnywhere': 0, 'c_stringBegin': 1, 'c_stringEnd': 2,
                          'c_playerAny': -1, 'c_maxPlayers': 16, 'c_unitCountAll': 0,
                          'c_timeGame': 0, 'c_timeReal': 1, 'c_playerPropMinerals': 0,
                          'c_playerPropVespene': 1, 'c_invalidDialogControlId': -1}
        self.current_trigger = None
        self.catalog = catalog.clone() if catalog is not None else Catalog(root)
        for path in (self.root / 'extracted/zhCN.SC2Data/LocalizedData').glob('*.txt'):
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                if '=' in line:
                    k,v = line.split('=',1)
                    self.strings[k] = v
        ref = self.root / 'dependencies/official/mods/core.sc2mod/base.sc2data/triggerlibs/natives.galaxy'
        if not ref.exists(): ref=self.root / 'analysis/native_reference.galaxy'
        refs=[ref]+list((self.root/'dependencies/official/mods/core.sc2mod/base.sc2data/triggerlibs/gamedata').glob('*.galaxy'))
        constant_expressions={}
        for ref in refs:
          if ref.exists():
            for match in re.finditer(r'^const\s+(?:int|fixed|bool|string)\s+(\w+)\s*=\s*([^;]+);', ref.read_text(encoding='utf-8-sig'), re.M):
                expr = match[2].strip()
                try:
                    import ast
                    self.constants[match[1]] = ast.literal_eval(expr.replace('true','True').replace('false','False'))
                except (ValueError, SyntaxError):
                    if expr in self.constants: self.constants[match[1]] = self.constants[expr]
                    else:constant_expressions[match[1]]=expr
        def constant_value(node):
            import ast
            from .galaxy import VM
            if isinstance(node,ast.Constant):return node.value
            if isinstance(node,ast.Name):return self.constants[node.id]
            if isinstance(node,ast.UnaryOp):
                v=constant_value(node.operand)
                if isinstance(node.op,ast.USub):return -v
                if isinstance(node.op,ast.Invert):return ~v
            if isinstance(node,ast.BinOp):
                operators={ast.LShift:'<<',ast.RShift:'>>',ast.BitOr:'|',ast.BitAnd:'&',ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}
                return VM.binary(operators[type(node.op)],constant_value(node.left),constant_value(node.right))
            raise ValueError('Nonconstant expression')
        for _ in range(5):
            for k,expr in list(constant_expressions.items()):
                try:self.constants[k]=constant_value(ast.parse(expr,mode='eval').body);del constant_expressions[k]
                except (ValueError,KeyError,SyntaxError):pass

    def constant(self, name):
        if name in self.constants: return self.constants[name]
        # UI enums only: their numeric values do not enter the game state.
        if name.startswith(('c_anchor','c_align','c_dialog','c_triggerImage','c_triggerBlend','c_messageArea','c_sound','c_textTag')):
            self.constants[name] = name
            return name
        raise UnsupportedNative('Unknown native constant: ' + name)

    def call(self, name, *a):
        self.native_calls[name] += 1
        if name in ('DialogCreate', 'DialogControlCreate',
                    'libNtve_gf_CreateDialogItemImage', 'libNtve_gf_CreateDialogItemLabel'):
            # Stable unique handles are used by the map's target-button routing.
            handle = self.handles.get('next_ui_handle', 1)
            setitem(self.handles, 'next_ui_handle', handle + 1)
            setitem(self.handles, 'last_dialog' if name == 'DialogCreate' else 'last_control', handle)
            return handle
        if name == 'DialogLastCreated': return self.handles.get('last_dialog', -1)
        if name == 'DialogControlLastCreated': return self.handles.get('last_control', -1)
        if name == 'UnitXPGainEnable':
            if a[0]: setitem(a[0], 'xp_gain_enabled', a[2])
            return
        if name == 'libNtve_gf_TriggerExecuteByName':
            return self.call('TriggerExecute', Trigger(a[0]), a[1], a[2])
        if name == 'TriggerAddEventGeneric':
            setitem(self.events,a[1],self.events.get(a[1],[])+[a[0]])
            return
        if name == 'TriggerSendEvent':
            for trigger in list(self.events.get(a[0],[])):self.call('TriggerExecute',trigger,True,True)
            return
        if name == 'UnitCreate':
            group=[{'type':a[1],'owner':a[3],'position':a[4],'custom':{},'behaviors':{},'alive':True} for _ in range(a[0])]
            setitem(self.handles,'last_group',group)
            setitem(self.handles,'last_unit',group[-1] if group else None)
            touch_list(self.handles['units']);self.handles['units'].extend(group)
            return
        if name == 'libNtve_gf_CreateUnitsWithDefaultFacing':return self.call('UnitCreate',*a,0.0)
        if name == 'RegionEntireMap':return None
        if name == 'UnitGroup' and a[0]=='ResourceBlocker':return [u for u in self.handles['units'] if u['type']==a[0] and u['owner']==a[1] and u['alive']]
        if name == 'UnitGroupClosestToPoint':return min(a[0] or [],key=lambda u:sum((x-y)**2 for x,y in zip(u['position'],a[1])),default=None)
        if name == 'UnitSetHeight':
            # Display-only animation state; interpolation time is not simulated.
            if a[0]:setitem(a[0],'height',float(a[1]))
            return
        if name == 'UnitGetHeight':return a[0].get('height',0.0) if a[0] else 0.0
        if name == 'PlayerCreateEffectUnit':
            # v1.3.5.13 scorched-earth display burn (UnknownEffect49).
            # The source removes the shop/card separately; this creates VFX only.
            if a[1] != 'UnknownEffect49':
                raise UnsupportedNative('Unaudited effect: '+repr(a[1]))
            self.ignored[name]+=1;return
        if name == 'libNtve_gf_MakeUnitInvulnerable':
            if a[0]:setitem(a[0],'invulnerable',a[1])
            return
        if name == 'UnitLastCreated':return self.handles['last_unit']
        if name == 'UnitLastCreatedGroup':return self.handles['last_group']
        if name == 'libNtve_gf_SendActorMessageToUnit' or name.startswith('libNtve_gf_SetDialogItem'):self.ignored[name]+=1;return
        if name == 'libNtve_gf_UnitsInUnitGroupWithCustomValue':return [u for u in a[0] or [] if u['custom'].get(a[1],0)==a[2]]
        if name in ('IntToDateTime','DateTimeToInt'): return a[0]
        if name == 'libNtve_gf_ConvertBooleanToString': return 'true' if a[0] else 'false'
        if name == 'libNtve_gf_ConvertStringToBoolean': return (a[0] or '').lower() == 'true'
        if name == 'StringExternal': return self.strings.get(a[0], a[0])
        if name == 'UnitTypeGetName': return self.strings.get('Unit/Name/'+(a[0] or ''),a[0] or '')
        if name == 'CatalogFieldValueCount' and a[0] == self.constants['c_gameCatalogUnit'] and a[2] == 'AbilArray':
            return len(self.catalog.array(self.catalog.units, a[1], 'AbilArray'))
        if name == 'CatalogFieldValueGet' and a[0] == self.constants['c_gameCatalogUnit'] and re.fullmatch(r'AbilArray\[\d+\]\.Link', a[2]):
            index = int(re.search(r'\d+', a[2])[0])
            values = self.catalog.array(self.catalog.units, a[1], 'AbilArray')
            return values[index].get('Link', '') if index < len(values) and values[index] is not None else ''
        if name == 'AbilityClass':
            if not a[0]: return 0
            records = self.catalog.abilities.get(a[0])
            if not records: raise GalaxyError('Unknown ability class: '+a[0])
            key = 'c_classId'+records[-1].tag
            if key not in self.constants: raise UnsupportedNative('Unknown ability class constant: '+key)
            return self.constants[key]
        if name == 'CatalogFieldValueGet' and a[0] == self.constants['c_gameCatalogAbil'] and a[2] == 'InfoArray[0].Unit':
            values = self.catalog.array(self.catalog.abilities, a[1], 'InfoArray')
            if not values or values[0] is None: return ''
            node = values[0]
            child = node.find('Unit')
            return node.get('Unit') or (child.get('value', '') if child is not None else '')
        if name == 'UnitTypeGetCost': return self.catalog.cost(a[0], 'Minerals' if a[1]==self.constants.get('c_unitCostMinerals',0) else 'Vespene')
        if name == 'UnitTypeGetProperty':
            # Core natives.galaxy defines the property IDs. These are base
            # unit-type maxima, so read layered catalog data, not live units.
            fields = {self.constants['c_unitProp'+field]: field
                      for field in ('LifeMax', 'ShieldsMax', 'EnergyMax')}
            if a[1] not in fields:
                raise UnsupportedNative('Unsupported unit-type property: '+repr(a))
            if a[0] not in self.catalog.units or not self.catalog.complete_base:
                raise GalaxyError('Missing complete unit catalog for property lookup: '+str(a[0]))
            value = self.catalog.field(a[0], fields[a[1]])
            # Optional shield/energy maxima have zero as their engine default;
            # LifeMax is provided by the core CUnit default record.
            if value is None and fields[a[1]] == 'LifeMax':
                raise GalaxyError('Missing inherited LifeMax for '+str(a[0]))
            return float(value) if value is not None else 0.0
        if name == 'libNtve_gf_UnitMoverExists':
            # Core NativeLib.galaxy:5392: compare inherited Unit.Mover.
            if a[0] not in self.catalog.units:
                raise GalaxyError('Unknown unit for mover lookup: '+str(a[0]))
            return self.catalog.field(a[0], 'Mover') == a[1]
        if name == 'CatalogFieldValueGet' and a[0] == self.constants.get('c_gameCatalogUnit') and a[2] == 'UnitIcon':
            # Unit selection rewards request this presentation-only field.
            return self.catalog.field(a[1], 'UnitIcon') or ''
        if name == 'CatalogFieldValueGet' and a[0] == self.constants.get('c_gameCatalogActor') and a[2] == 'UnitIcon':
            return self.catalog.actor_icon(a[1])
        if name == 'UnitTypeTestAttribute':
            attrs={v:k[len('c_unitAttribute'):] for k,v in self.constants.items() if k.startswith('c_unitAttribute')}
            if a[1] not in attrs: raise UnsupportedNative('Unknown attribute '+str(a[1]))
            return self.catalog.attribute(a[0],attrs[a[1]])
        if name == 'UnitGetPosition': return a[0].get('position',(0.0,0.0)) if a[0] else (0.0,0.0)
        if name == 'UnitGetType': return a[0]['type'] if a[0] else ''
        if name == 'UnitGetOwner': return a[0]['owner'] if a[0] else 0
        if name == 'UnitIsAlive': return bool(a[0] and a[0]['alive'])
        if name in ('UnitRemove','UnitKill'):
            if a[0]: setitem(a[0],'alive',False)
            return
        if name == 'UnitGetCustomValue': return a[0]['custom'].get(a[1],0) if a[0] else 0
        if name == 'UnitSetCustomValue':
            if a[0]: setitem(a[0]['custom'],a[1],a[2])
            return
        if name == 'UnitGroupAdd':
            if a[1] is not None and not any(x is a[1] for x in a[0]): touch_list(a[0]);a[0].append(a[1])
            return
        if name == 'UnitGroupAddUnitGroup':
            for u in a[1] or []: self.call('UnitGroupAdd',a[0],u)
            return
        if name == 'UnitGroupRemoveUnitGroup':
            for u in list(a[1] or []):self.call('UnitGroupRemove',a[0],u)
            return
        if name == 'UnitGroupRemove':
            touch_list(a[0]);a[0][:]=[u for u in a[0] if u is not a[1]]; return
        if name == 'libNtve_gf_UnitGroupIsDead': return not any(u and u['alive'] for u in a[0] or [])
        if name == 'UnitGroupSelect': return
        if name in ('UnitHasBehavior2','UnitBehaviorCount'):
            v=a[0]['behaviors'].get(a[1],0) if a[0] else 0
            return bool(v) if name=='UnitHasBehavior2' else v
        if name == 'UnitBehaviorAdd':
            if a[0]:setitem(a[0]['behaviors'],a[1],a[0]['behaviors'].get(a[1],0)+a[3])
            return
        if name == 'UnitBehaviorRemove':
            if a[0]:setitem(a[0]['behaviors'],a[1],max(0,a[0]['behaviors'].get(a[1],0)-a[2]))
            return
        if name == 'UnitGetAttributePoint': return a[0]['custom'].get(('attribute',a[1],a[2]),0) if a[0] else 0
        if name == 'UnitSetAttributePoint':
            if a[0]:setitem(a[0]['custom'],('attribute',a[1],a[2]),a[3])
            return
        if name == 'libNtve_gf_RandomAngle': return self.rng.uniform(0,360)
        if name in ('libNtve_gf_CreateModelAtPoint','libNtve_gf_CreateModelOnUnit','libNtve_gf_ActorLastCreated'):
            self.ignored[name]+=1;return None
        if name == 'UnitGroupSelected': return []
        if name == 'UnitSetPosition':
            if a[0]:setitem(a[0],'position',a[1])
            return
        if name in ('IntToString','IntToText','StringToText','TextToString','TriggerGetFunction'):
            return a[0].name if isinstance(a[0], Trigger) else (str(a[0]) if a[0] is not None else '')
        if name in ('StringToInt','StringToFixed'):
            try: return int(a[0]) if name == 'StringToInt' else float(a[0])
            except (ValueError, TypeError): return 0
        if name in ('FixedToInt', 'TruncI'): return math.trunc(a[0])
        if name == 'IntToFixed': return float(a[0])
        if name in ('FixedToString','FixedToText'): return str(a[0]) if a[1]<0 else ('{:.%df}' % a[1]).format(a[0])
        if name == 'StringLength': return len(a[0] or '')
        if name == 'StringSub': return (a[0] or '')[max(a[1]-1,0):max(a[2],0)]
        if name == 'StringWord':
            parts = (a[0] or '').split(a[2])
            return parts[a[1]-1] if 0 < a[1] <= len(parts) else ''
        if name in ('StringFind','StringEqual','StringCompare'):
            x,y = a[0] or '', a[1] or ''
            if not a[2]: x,y = x.lower(),y.lower()
            if name == 'StringFind': return x.find(y)+1
            if name == 'StringEqual': return x == y
            return (x>y)-(x<y)
        if name == 'StringContains':
            x,y = a[0] or '', a[1] or ''
            if not a[3]: x,y = x.lower(),y.lower()
            if a[2] == self.constants.get('c_stringBegin'): return x.startswith(y)
            if a[2] == self.constants.get('c_stringEnd'): return x.endswith(y)
            return y in x
        if name == 'StringReplace': return (a[0] or '')[:a[2]-1]+(a[1] or '')+(a[0] or '')[a[3]:]
        if name == 'StringReplaceWord':
            if not a[1]: return a[0] or ''
            if a[4]: return (a[0] or '').replace(a[1],a[2] or '',a[3])
            return re.sub(re.escape(a[1]),lambda m:a[2] or '',a[0] or '',count=max(a[3],0),flags=re.I)
        if name in ('StringCase','StringUpper','StringLower'): return (a[0] or '').upper() if name != 'StringLower' and (len(a)<2 or a[1]) else (a[0] or '').lower()
        if name in ('AbsI','AbsF'): return abs(a[0])
        if name in ('MinI','MinF'): return min(a)
        if name in ('MaxI','MaxF'): return max(a)
        if name in ('ModI','ModF'): return a[0]-math.trunc(a[0]/a[1])*a[1]
        if name in ('Floor','FloorI','FloorF'): return math.floor(a[0])
        if name in ('CeilingI','CeilingF'): return math.ceil(a[0])
        if name in ('RoundI','RoundF'): return math.floor(a[0]+0.5)
        if name == 'SquareRoot': return math.sqrt(a[0])
        if name == 'Pow': return a[0]**a[1]
        if name == 'Pow2I':
            # Core natives.galaxy:2029. This map uses an integer hero count
            # as the exponent; do not guess fractional/overflow conversion.
            if a[0] != int(a[0]) or not 0 <= a[0] <= 30:
                raise UnsupportedNative('Pow2I outside supported integer exponent range: '+repr(a))
            return 1 << int(a[0])
        if name == 'RandomInt':
            if a[0]>a[1]:raise UnsupportedNative('RandomInt has reversed bounds {}; SC2 engine behavior requires validation'.format(a))
            return self.rng.randint(a[0],a[1])
        if name == 'RandomFixed': return self.rng.uniform(a[0],a[1])
        if name in ('PlayerGroupEmpty','UnitGroupEmpty'): return []
        if name in ('PlayerGroupAll','PlayerGroupActive'): return [1]
        if name == 'PlayerGroupSingle': return [a[0]]
        if name == 'PlayerGroupAdd':
            if a[1] not in a[0]: touch_list(a[0]);a[0].append(a[1]); a[0].sort()
            return
        if name == 'PlayerGroupRemove':
            if a[1] in a[0]: touch_list(a[0]);a[0].remove(a[1])
            return
        if name == 'PlayerGroupHasPlayer': return a[1] in (a[0] or [])
        if name == 'PlayerGroupNextPlayer': return next((x for x in sorted(a[0] or []) if x>a[1]),-1)
        if name == 'UnitGroupCount':
            group=a[0] or []
            if a[1]==self.constants.get('c_unitCountAlive'):return sum(u['alive'] for u in group)
            if a[1]==self.constants.get('c_unitCountDead'):return sum(not u['alive'] for u in group)
            return len(group)
        if name == 'PlayerGroupCount': return len(a[0] or [])
        if name in ('PlayerGroupPlayer','UnitGroupUnit','UnitGroupUnitFromEnd'): return a[0][a[1]-1] if a[0] and 0<a[1]<=len(a[0]) else (0 if name=='PlayerGroupPlayer' else None)
        if name in ('UnitGroupClear','PlayerGroupClear'):
            if a[0] is not None: touch_list(a[0]);a[0].clear()
            return
        if name == 'TriggerCreate': return Trigger(a[0])
        if name == 'TriggerEnable':
            if a[0] is not None: setitem(a[0].__dict__,'enabled',a[1])
            return
        if name == 'TriggerIsEnabled': return a[0] is not None and a[0].enabled
        if name == 'TriggerExecute':
            if a[0] is None: return False
            if not a[0].enabled: return False
            prev=self.current_trigger; self.current_trigger=a[0]
            try: return self.vm.call(a[0].name,a[1],True)
            finally: self.current_trigger=prev
        if name == 'TriggerEvaluate': return self.vm.call(a[0].name, True, False)
        if name == 'TriggerGetCurrent': return self.current_trigger
        if name.startswith('TriggerAddEvent'): return None # actions are explicitly dispatched by the environment
        if name.startswith('DataTableSet'):
            setitem(self.data,(a[0],a[1]),a[2]); return
        if name.startswith('DataTableGet'):
            typ=name[len('DataTableGet'):]
            return self.data.get((a[0],a[1]), {'Int':0,'Fixed':0.0,'Bool':False,'String':''}.get(typ))
        if name == 'DataTableValueRemove': popitem(self.data,(a[0],a[1])); return
        if name == 'DataTableValueExists': return (a[0],a[1]) in self.data
        if name == 'TextExpressionSetToken': setitem(self.text_tokens,(a[0],a[1]),a[2]); return
        if name == 'TextExpressionAssemble':
            s=self.strings.get(a[0],a[0])
            def replace_token(match):
                key=(a[0],match.group(1) or match.group(2))
                if key not in self.text_tokens:return match.group(0)
                value=self.text_tokens[key]
                return '' if value is None else str(value)
            # SC2 localization uses ~A~, not HTML tags. Substitute in one
            # pass so token contents aren't accidentally expanded a second time.
            return re.sub(r'~(\w+)~|<(\w+)>',replace_token,s)
        if name in ('TextWithColor','TextWithStyle'): return a[0] or ''
        if name in ('Color','ColorWithAlpha','Point','Point3'): return tuple(a)
        if name == 'RegionRect': return tuple(a)
        if name in ('AbilityCommand','UnitFilter'): return tuple(a)
        if name == 'TimerCreate': return {'elapsed':0.0,'duration':0.0}
        if name == 'PointGetX': return (a[0] or (0,0))[0]
        if name == 'PointGetY': return (a[0] or (0,0))[1]
        if name == 'PointWithOffsetPolar':
            p=a[0] or (0.0,0.0)
            return (p[0]+a[1]*math.cos(math.radians(a[2])),p[1]+a[1]*math.sin(math.radians(a[2])))
        if name == 'PointFromId': return (0.0,0.0)
        if name in ('SoundLink','RegionFromId','CameraInfoFromId'): return a[0]
        if name == 'GameAttributeGameValue': return '0002' if a[0] == '17' else '0001'
        if name == 'GameIsTestMap': return False
        if name == 'PlayerName': return 'Agent'
        if name == 'EventPlayer':return 1 # all environment actions are player 1 events
        if name == 'PlayerGetRace': return 'Terr'
        if name == 'PlayerGetPropertyInt': return 0 # actual shop resources live in Galaxy globals
        if name == 'TriggerDebugOutput': return
        if name == 'Wait': raise UnsupportedNative('Wait requires an explicit phase boundary, not real-time execution')
        # Presentation-only natives, audited independently of game rules.
        if name.startswith(('DialogSet','DialogControlSet','DialogDestroy','DialogControlDestroy',
                            'UIDisplay','UISet','SoundPlay','SoundStop','TextTagSet','TextTagDestroy',
                            'CameraFollow','CameraApply','PingDestroy','ActorSend','Preload')):
            self.ignored[name] += 1; return
        raise UnsupportedNative('Native not implemented: {}{}'.format(name, repr(a)[:220]))
