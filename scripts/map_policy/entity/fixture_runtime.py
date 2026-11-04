"""Assemble an isolated Galaxy numerical fixture; never enable live AI here."""
from pathlib import Path
import re
from ..v4.adapters.source import function_body
from ..v4.compiled_dots import generate
from .galaxy import heads,encoder,attention,forward,cache
from .packed_dot import source as packed_dot
from .source_check import declared_calls
from .prune_legacy import prune


def replace(source,name,body):
    start,end,_=function_body(source,name)
    return source[:start]+body+source[end:]


def packed_weight_reader(count):
    return f'''int N4WeightRaw (int i) {{
    int packed;
    if(i<0 || i>={count}) {{ N4Fail("weight bounds");return 0; }}
    packed=n4_weights[i/8192][(i/2)%4096];
    if(i%2==0) {{ return (packed & 65535)-32768; }}
    return ((packed >> 16) & 65535)-32768;
}}'''


def assemble(base,values,layout,cases,checkpoint,compiled_kernels=True,kernel_plan='bounded'):
    if cases<1:raise ValueError('A numerical fixture needs at least one case')
    original=base
    legacy=Path(__file__).parents[1].joinpath('v4/runtime.galaxy.in').read_text('utf8')
    count=layout['stored_values']
    old_count=int(re.search(r'i >= (\d+)',function_body(base,'N4WeightRaw')[2])[1])
    # Full expansion of all matrices prevents this map from initializing even
    # with packed weights. Expand the repeated QKV/FF1 kernels within a bound.
    selected={name:shape for name,shape in layout['shapes'].items()
              if name.startswith('relations.') and name.endswith(('qkv.weight','ff1.weight'))}
    if kernel_plan in ('transformer','hot'):
        selected={name:shape for name,shape in layout['shapes'].items() if name.startswith('relations.')}
        if kernel_plan=='hot':
            extra={'head.token.weight','head.readout.weight','head.global.weight','readout.0.weight','kind_head.weight','local_head.2.weight'}
            selected.update({name:shape for name,shape in layout['shapes'].items() if name in extra})
    elif kernel_plan=='full':selected=layout['shapes']
    elif kernel_plan!='bounded':raise ValueError('Unknown compiled kernel plan')
    code,compiled=generate(values,layout['offsets'],selected)
    limits={'bounded':(245760,6),'transformer':(393216,9),'hot':(550000,12),'full':(611968,14)}
    if compiled['coefficients']>limits[kernel_plan][0] or compiled['source_bytes']>limits[kernel_plan][1]*1024*1024:
        raise ValueError('Entity compiled kernel budget exceeded')
    if not compiled_kernels:
        code='bool N4CompiledDot (int offset, int count, int bias) { return false; }\n'
    for name in ('N4Linear','N4Norm','N4Worker'):
        body=function_body(legacy,name)[2].replace('WEIGHT_COUNT',str(count))
        if name=='N4Linear':body=body.replace('inputs > 884','inputs > 644')
        if name=='N4Worker':body=body.replace('    else if (n4_job == 3) { N4ActionProjectionStep(); }\n','')
        base=replace(base,name,body)
    base=re.sub(r'int\[\d+\] n4_input;', 'int[644] n4_input;',base)
    # Galaxy cannot initialize this map with the full million-int weight array.
    # Every Q12 weight fits int16; retain both exact signed values in one int32.
    if any(not -32768<=v<=32767 for v in values):raise ValueError('Packed Q12 weight overflow')
    base=re.sub(r'int\[\d+\]\[4096\] n4_weights;', f'int[{(count+8191)//8192}][4096] n4_weights;',base)
    base=replace(base,'N4WeightRaw',packed_weight_reader(count))
    base=replace(base,'N4DotParts',packed_dot(count))
    maxima=[]
    for name,shape in layout['shapes'].items():
        if len(shape)==2 and name.endswith('weight'):
            offset=layout['offsets'][name]
            maximum=max(1,max(abs(v) for v in values[offset:offset+shape[0]*shape[1]]))
            maxima.append(f'    if(offset=={offset}) {{ return {maximum}; }}')
    base=replace(base,'N4Maximum','int N4Maximum (int offset) {\n'+'\n'.join(maxima)+'\nreturn 32768;\n}')
    for name in ('N4LoadBlock','N4LoadTick'):
        body=function_body(base,name)[2]
        body,n=re.subn(r'\b'+str(old_count)+r'\b',str(count),body)
        if not n:raise ValueError('Missing loader count: '+name)
        if name=='N4LoadBlock':
            body,n=re.subn(r'UserDataGetString\("[^"]+",', 'UserDataGetString("SC2NNEntityFixture",',body)
            if n!=1:raise ValueError('Missing fixture weight catalog boundary')
            assignment='n4_weights[n4_loaded/4096][n4_loaded%4096] = value;'
            if body.count(assignment)!=1:raise ValueError('Missing unpacked weight assignment')
            body=body.replace(assignment,'''if(n4_loaded%2==0) { n4_weights[n4_loaded/8192][(n4_loaded/2)%4096]=value+32768; }
        else { n4_weights[n4_loaded/8192][(n4_loaded/2)%4096] |= ((value+32768)<<16); }''')
            body=body.replace('n4_weights[n4_loaded/4096][n4_loaded%4096]+32768','value+32768')
        if name=='N4LoadTick':
            body,n=re.subn(r'n4_compiledSum != \d+ \|\| n4_compiledWeightedSum != \d+',
                f'n4_compiledSum != {compiled["checksum"]} || n4_compiledWeightedSum != {compiled["weighted_checksum"]}',body)
            if n!=1:raise ValueError('Missing compiled checksum boundary')
        base=replace(base,name,body)
    base=replace(base,'N4Attention','void N4Attention () { N5Attention(); }')
    base=replace(base,'N4Forward','void N4Forward () { N5Forward(); }')
    base=replace(base,'N4ResetCaches','void N4ResetCaches () { N5ResetCaches(); N5ResetResults(); }')
    base=replace(base,'N4OnReady','void N4OnReady () { N5ResetCaches(); N5ActionCoordinates(); TriggerExecute(TriggerCreate("N4FixtureLoop"),false,false); }')
    base=base.replace('bool n4_profileFrames = false;','bool n4_profileFrames = true;')
    body=function_body(base,'N4Boot')[2].replace('BankLoad("SC2NNV4",1)','BankLoad("SC2NNEntityFixture",1)')
    body,n=re.subn(r'(BankValueSetFromString\(n4_bank,"status","checkpoint",)"[^"]+"',r'\g<1>"'+checkpoint+'"',body)
    if n!=1:raise ValueError('Missing fixture checkpoint identity')
    # Boot reloads immutable Mod weights; invalidate both cache levels first.
    body=body.replace('BankWait(n4_bank);', 'BankWait(n4_bank);\n    N5InvalidateModel();')
    base=replace(base,'N4Boot',body)
    body=function_body(base,'N4FixtureLoop')[2]
    body=body.replace('BankValueSetFromInt(n4_bank,"cache","pool_hits",n4_poolHits);',
        'BankValueSetFromInt(n4_bank,"cache","pool_hits",n4_poolHits); BankValueSetFromInt(n4_bank,section,"encoding_hits",n5_cacheHits); BankValueSetFromInt(n4_bank,section,"encoding_misses",n5_cacheMisses); BankValueSetFromInt(n4_bank,section,"qkv_hits",n5_qkvHits); BankValueSetFromInt(n4_bank,section,"qkv_misses",n5_qkvMisses);')
    body,n=re.subn(r'n4_case < \d+',f'n4_case < {cases}',body)
    if n!=1:raise ValueError('Fixture count boundary changed')
    base=replace(base,'N4FixtureLoop',body)
    base=replace(base,'N4LoadFixture','''void N4LoadFixture () {
    int i=0;int row=0;
    n4_fixtureCursor=0;n5_snapshotReady=false;
    if(N4FixtureRead()!=3213) { N4Fail("entity fixture size");return; }
    while(i<1359) { n5_features[i]=N4FromRaw(N4FixtureRead());i+=1; }
    i=0;while(i<59) { n5_templates[i]=N4FixtureRead();i+=1; }
    while(row<7) { i=0;while(i<241) { n5_counts[row][i]=N4FixtureRead();i+=1; } row+=1; }
    i=0;while(i<20) { n5_menuUnits[i]=N4FixtureRead();i+=1; }
    i=0;while(i<88) { n4_mask[i]=N4FixtureRead()!=0;i+=1; }
    n5_snapshotReady=true;
}''')
    declarations=[];functions=[]
    for part in (cache(layout),heads(layout),encoder(layout),attention(layout),forward()):
        first=re.search(r'^(?:void|bool|int|fixed|string) \w+ \(',part,re.M).start()
        declarations.append(part[:first]);functions.append(part[first:])
    preamble='\n'.join(declarations)+'\nvoid N5Attention ();\nvoid N5Forward ();\nvoid N5ActionCoordinates ();\nvoid N5ResetCaches ();\nvoid N5ResetResults ();\nvoid N5InvalidateModel ();\n'
    base=preamble+base+'\n'+'\n'.join(functions)
    base,pruned=prune(base,code)
    declared_calls(base)
    if function_body(base,'N4Run')[2]!=function_body(original,'N4Run')[2]:
        raise ValueError('Fixture changed the base scheduling budget')
    return base,code,dict(compiled=compiled,kernel_plan=kernel_plan,pruned_legacy=pruned,source_weight_values=old_count,
                         entity_weight_values=count,packed_int32_slots=(count+1)//2,
                         fixture_cases=cases,compiled_kernels=compiled_kernels,live_ai_enabled=False)
