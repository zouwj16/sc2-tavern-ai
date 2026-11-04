"""Render the new entity actor's Galaxy components from its tensor layout."""
from pathlib import Path
import re
from .contract import KINDS,ROWS


def template(name, layout=None):
    source=Path(__file__).with_name(name+'.galaxy.in').read_text('utf8')
    d=(layout or {}).get('contract',{}).get('token_width',128)
    layers=(layout or {}).get('contract',{}).get('layers',3)
    if d==128 and layers==3:return source
    # Transform only symbolic template dimensions, before inserting offsets.
    if name=='cache':
        source=re.sub(r'((?:string|fixed|int|bool))\[128\]',r'\1[CACHE_SLOTS]',source)
        source=source.replace('while(i<128)', 'while(i<CACHE_SLOTS)',1)
        source=source.replace('slot<128','slot<CACHE_SLOTS').replace('%128','%CACHE_SLOTS')
    if name=='attention':
        source=source.replace('[32]','[TOKEN_SLOTS]').replace('n4_count>32','n4_count>TOKEN_SLOTS')
        source=source.replace('MinI(32,524287/v)','MinI(TOKEN_SLOTS,524287/v)')
        source=re.sub(r'\b32\b',str(d//4),source)
        source=source.replace('0.176776695297',format((d//4)**-.5,'.12f'))
        source=source.replace('n4_count*64',f'n4_count*{d//2}')
        source=source.replace('while(layer<3',f'while(layer<{layers}')
    dimensions={128:d,256:2*d,384:3*d,640:5*d,644:5*d+4}
    source=re.sub(r'\b(?:128|256|384|640|644)\b',lambda m:str(dimensions[int(m[0])]),source)
    return source.replace('CACHE_SLOTS','128').replace('TOKEN_SLOTS','32')


def cache(layout=None):
    return template('cache',layout)


def encoder(layout):
    source=template('encoder',layout)
    contract=layout['contract'];g=contract['global_features'];p=contract.get('policy_units',241)
    # These are feature coordinates in the template, before weight offsets are
    # substituted. Neither unit IDs nor quantized model constants are shifted.
    source=re.sub(r'\b390\b',str(g),source)
    source=re.sub(r'\b241\b',str(p),source)
    source=source.replace('hero>49','hero>'+str(contract['heroes'])).replace('purpose>19','purpose>'+str(26 if contract.get('hero_memories') else 19))
    source=re.sub(r'n5_features\[(\d+)',lambda m:'n5_features['+str(int(m[1])+(g-390 if int(m[1])>=298 and int(m[1])!=g else 0)),source)
    source=source.replace('offset=1055+',f'offset={g+665}+')
    source=source.replace('fixed[1359] n5_features;',f'fixed[{contract["features"]}] n5_features;')
    source=source.replace('int[59] n5_templates;',f'int[{contract["templates"]}] n5_templates;')
    if layout['contract'].get('pending_rewards'):
        # Apply the residual before caching the context token.
        needle='    }\n    N5SaveToken(0);'
        assert needle in source
        source=source.replace(needle,'    N5EncodePendingRewards();\n'+needle,1)
        source+='''
void N5EncodePendingRewards () {
    int i=0;
    int row=0;
    int q;
    int id;
    while(i<128) { n5_rewardContext[i]=n4_work[0][i];i+=1; }
    i=0;while(i<32) { n5_rewardSum[i]=0.0;i+=1; }
    while(row<80 && !n4_failed && !n4_cancelled) {
        q=59+row*5;id=n5_templates[q];
        if(id>0) {
            i=0;while(i<4) { n4_work[0][i]=N4LogInt(n5_templates[q+1+i])*0.2;i+=1; }
            N4Linear(0,1,1,4,32,W5("reward.features.weight"),W5("reward.features.bias"));
            i=0;while(i<32) { n5_rewardSum[i]+=N4Tanh(n4_work[1][i]+N4Weight(W5("reward.template")+id*32+i));i+=1; }
        }
        row+=1;
    }
    i=0;while(i<32) { n4_work[0][i]=n5_rewardSum[i];i+=1; }
    N4Linear(0,1,1,32,128,W5("reward.projection.weight"),W5("reward.projection.bias"));
    i=0;while(i<128) { n4_work[0][i]=n5_rewardContext[i]+n4_work[1][i];i+=1; }
}
'''
        d=layout['contract']['token_width']
        source=source.replace('while(i<128) { n5_rewardContext',f'while(i<{d}) {{ n5_rewardContext')
        source=source.replace('1,32,128,W5("reward.projection',f'1,32,{d},W5("reward.projection')
        source=source.replace('while(i<128) { n4_work[0][i]=n5_rewardContext',f'while(i<{d}) {{ n4_work[0][i]=n5_rewardContext')
    if contract.get('hero_memories'):
        from .hero_memory_encoder import emit
        needle='    }\n    N5SaveToken(0);'
        assert needle in source
        source=source.replace(needle,'    N5EncodeHeroMemories();\n'+needle,1)
        source+=emit(contract)
    return re.sub(r'W5\("([^"]+)"\)',lambda m:str(layout['offsets'][m[1]]),source)


def forward():
    return (Path(__file__).with_name('result_cache.galaxy.in').read_text('utf8')+'\n'+
            Path(__file__).with_name('forward.galaxy.in').read_text('utf8'))


def heads(layout):
    source=template('heads',layout)
    d=layout['contract']['token_width'];h=layout['contract'].get('local_head_width',d)
    if h!=d:
        for name in ('readout','global'):
            source=source.replace(f'N4Linear(0,1,1,{d},{d},W5("head.{name}.weight")',f'N4Linear(0,1,1,{d},{h},W5("head.{name}.weight")')
        source=source.replace(f'N4Linear(0,1,needed,{d},{d},',f'N4Linear(0,1,needed,{d},{h},')
        source=source.replace(f'N4Linear(0,1,1,{d},1,W5("local_head.2.weight")',f'N4Linear(0,1,1,{h},1,W5("local_head.2.weight")')
        source=source.replace(f'n5_headToken[mapped][i]=n4_work[1][row*{d}+i]',f'n5_headToken[mapped][i]=n4_work[1][row*{h}+i]')
        source=source.replace(f'kind*{d}+i',f'kind*{h}+i')
        # Only projection-result and local-score loops use the narrower head;
        # context/token input copies retain the residual width.
        source=source.replace(f'while(i<{d}) {{ n5_headShared',f'while(i<{h}) {{ n5_headShared')
        source=source.replace(f'while(i<{d}) {{ n5_headToken',f'while(i<{h}) {{ n5_headToken')
        source=source.replace(f'while(i<{d}) {{\n                n4_work[0][i]=N4Gelu',f'while(i<{h}) {{\n                n4_work[0][i]=N4Gelu')
        old=f'''while(i<{d}) {{
        n5_headShared[i]=n4_work[1][i]+N4Weight(W5("head.bias")+i);
        n4_work[0][i]=n5_tokens[0][i]; i+=1;
    }}'''
        new=f'''while(i<{h}) {{ n5_headShared[i]=n4_work[1][i]+N4Weight(W5("head.bias")+i);i+=1; }}
    i=0;while(i<{d}) {{ n4_work[0][i]=n5_tokens[0][i];i+=1; }}'''
        assert old in source;source=source.replace(old,new)
    source=re.sub(r'W5\("([^"]+)"\)',lambda m:str(layout['offsets'][m[1]]),source)
    lines=['void N5ActionCoordinates () {']
    for i,(kind,row) in enumerate(zip(KINDS,ROWS)):
        lines.append(f'    n5_actionKind[{i}]={kind}; n5_actionRow[{i}]={row};')
    lines.append('}')
    return source+'\n'+'\n'.join(lines)+'\n'


def attention(layout):
    source=template('attention',layout)
    d=layout['contract']['token_width'];ff=layout['contract'].get('ffn_width',2*d)
    source=source.replace(f'n4_count,{d},{2*d},N5LayerOffset(layer,8)',f'n4_count,{d},{ff},N5LayerOffset(layer,8)')
    source=source.replace(f'i<n4_count*{2*d}',f'i<n4_count*{ff}')
    source=source.replace(f'n4_count,{2*d},{d},N5LayerOffset(layer,10)',f'n4_count,{ff},{d},N5LayerOffset(layer,10)')
    source=re.sub(r'W5\("([^"]+)"\)',lambda m:str(layout['offsets'][m[1]]),source)
    fields=('norm1.weight','norm1.bias','qkv.weight','qkv.bias','proj.weight','proj.bias',
            'norm2.weight','norm2.bias','ff1.weight','ff1.bias','ff2.weight','ff2.bias')
    lines=['int N5LayerOffset (int layer, int field) {']
    for layer in range(layout.get('contract',{}).get('layers',3)):
        for field,name in enumerate(fields):
            offset=layout['offsets'][f'relations.{layer}.{name}']
            lines.append(f'    if(layer=={layer} && field=={field}) {{ return {offset}; }}')
    lines+=['    N4Fail("entity layer offset"); return 0;','}']
    return source+'\n'+'\n'.join(lines)+'\n'
