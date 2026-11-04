"""Generate native scalar queries and an exact unit vocabulary for entity input.

The remaining context/hero/role encoder is deliberately not filled with zeros.
This module is a component, not a complete snapshot encoder.
"""
import re


def scalar_queries(tables, symbols, source):
    inverse={value:key for key,value in symbols.items()}
    primitive={m[2]:m[1] for m in re.finditer(
        r'^(bool|int|fixed)(?:\[[^;]+\])*\s+(gv_\w+)\s*(?:=|;)',source,re.M)}
    lines=['void N5ReadNativeScalars (int player) {'];bindings=[]
    def emit(name,index,subscript):
        physical=inverse.get(name,name)
        if physical not in primitive:raise ValueError('Missing native scalar: '+name)
        expr=physical+subscript;kind=primitive[physical]
        if kind=='bool':expr='BoolToInt('+expr+')'
        # Template identity is always translated into the model's registry.
        if name in ('gv_与有荣焉抽出卡牌','gv_部署卡牌模板索引',
                    'gv_泽拉图找到卡牌','gv_泽拉图记录卡牌模板'):
            expr='N4ModelTemplate('+expr+')'
        transform='N5NormalizeFixed' if kind=='fixed' else 'N5NormalizeInt'
        lines.append(f'    n5_features[{index}]={transform}({expr});')
        bindings.append(dict(feature=index,logical=name,physical=physical+subscript,type=kind))
    for name,index in tables.players.items():emit(name,16+index,'[player]')
    offsets=sorted(tables.positions.items(),key=lambda v:v[1])
    end=len(tables.arrays['position_defaults']);start=16+len(tables.players)
    for i,(name,offset) in enumerate(offsets):
        size=(offsets[i+1][1] if i+1<len(offsets) else end)-offset
        for slot in range(size):emit(name,start+offset+slot,f'[player][{slot}]')
    lines.append('}')
    return '\n'.join(lines)+'\n',bindings


def vocabulary(tables, architecture):
    ids=list(map(int,tables.arrays['policy_unit_ids']))
    if ids!=architecture['count_unit_ids']:
        raise ValueError('Source unit coordinates differ from the frozen checkpoint')
    names={index:name for name,index in tables.units.items()}
    return [dict(index=i,source_id=value,unit='' if value==0 else names[value])
            for i,value in enumerate(ids)]
