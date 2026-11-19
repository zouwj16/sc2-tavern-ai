"""Refresh the supported production entity actor, retaining native map behavior."""
import hashlib
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from scripts.map_policy.text_edit import apply
from scripts.map_policy.v4.adapters.source import function_body
from scripts.map_policy.v4.compiled_dots import generate
from .compiled_span import flatten_input, generate as span
from .export import export
from .galaxy import encoder, heads, attention


def replace(source,name,body):
    start,end,_=function_body(source,name)
    return source[:start]+body+source[end:]


def substitute(pattern,replacement,text):
    text,count=re.subn(pattern,replacement,text)
    if count!=1:raise ValueError('Expected one production boundary: '+pattern)
    return text


def resize_weight_bounds(source,old_count,new_count):
    """Resize loader bounds without rewriting generated tensor addresses."""
    for name in ('N4WeightRaw','N4DotParts','N4Linear','N4LoadBlock','N4LoadTick'):
        body=function_body(source,name)[2]
        body=re.sub(r'\b'+str(old_count)+r'\b',str(new_count),body)
        source=replace(source,name,body)
    return source


def refresh(dev,mod,checkpoint,mod_name,budget,report_path,*,hero_evaluations=None):
    import torch
    torch.set_num_threads(2)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    values,layout=export(state);values=values.tolist()
    if layout['contract']['token_width']!=128:raise ValueError('Production runtime requires token width 128')
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    source=(dev/'SC2NN/V4.galaxy').read_text('utf8');original=source
    from .skill_masks import install as install_skill_masks
    source=install_skill_masks(source)
    if layout['contract'].get('pending_rewards'):
        from .pending_rewards import install
        source=install(source)
        source='void N5EncodePendingRewards ();\n'+source
    hero_tables=None
    if layout['contract'].get('hero_memories'):
        import json
        import numpy as np
        from sc2shop.gpu.tables import compile_tables
        from sc2shop.gpu.runtime import unit_descriptors
        from .heroes63 import install
        from .descriptors import encode as descriptor_tables
        from .economy import encode as economic_tables
        symbols=json.loads((Path(__file__).resolve().parents[3]/'sc2shop/rules/analysis/symbols.json').read_text('utf8'))
        labels=dict(line.split('=',1) for line in (dev/'zhCN.SC2Data/LocalizedData/GameStrings.txt').read_text('utf-8-sig').splitlines() if '=' in line)
        tables=compile_tables()
        if state['architecture']['count_unit_ids']!=tables.arrays['policy_unit_ids'].tolist():
            raise ValueError('Checkpoint unit coordinates differ from the current native map adapter')
        source,hero_audit=install(source,(dev/'MapScript.galaxy').read_text('utf-8-sig'),symbols,labels,layout['contract'],tables)
        source='void N5EncodeHeroMemories ();\n'+source
        descriptors=state.get('applied_profile',{}).get('policy_descriptors',state['architecture'].get('policy_descriptors'))
        if descriptors is None:descriptors=unit_descriptors(tables.arrays,32)
        desc,_=descriptor_tables(np.asarray(descriptors,dtype=np.float32),state['architecture']['count_unit_ids'])
        econ,_=economic_tables(tables.arrays['unit_values'][:,0],state['architecture']['count_unit_ids'])
        hero_tables=desc+'\n'+econ
    decision=function_body(source,'N4Decision')[2]
    if 'N4DifficultySelect(' not in decision or 'n4_difficultyChanges[player] += 1;' not in decision:
        raise ValueError('Use the released map with the difficulty commit fix')
    if 'N4BridgeStart();' not in function_body(source,'N4OnReady')[2]:
        raise ValueError('Expected a normal production map, not a fixture')
    old_count=int(re.search(r'i>=([0-9]+)',function_body(source,'N4WeightRaw')[2])[1])
    # Previous literal tables belong to the previous checkpoint, including when
    # the new actor no longer needs any out-of-int16 folded coefficients.
    for helper in ('N5KindWeight','N5LogCountWeight','N5Role1Weight'):
        if re.search(r'^fixed '+helper+r' \(int index\) \{',source,re.M):
            source=replace(source,helper,'')
            source=source.replace(f'fixed {helper} (int index);\n','')
    for template in (encoder(layout),heads(layout),attention(layout)):
        for name in re.findall(r'^(?:void|bool|int|fixed|string) (\w+) \(',template,re.M):
            body=function_body(template,name)[2]
            if re.search(r'^(?:void|bool|int|fixed|string) '+name+r' \([^\n]*\) \{',source,re.M):source=replace(source,name,body)
            else:source+='\n'+body+'\n'
    normalization=Path(__file__).with_name('residual_norm.galaxy.in').read_text('utf8')
    helper=function_body(normalization,'N5NormRaw')[2]
    if re.search(r'^int N5NormRaw \(',source,re.M):
        source=replace(source,'N5NormRaw',helper)
    else:
        position=function_body(source,'N4Norm')[0]
        source=source[:position]+helper+'\n'+source[position:]
    source=replace(source,'N4Norm',function_body(normalization,'N4Norm')[2])
    overflow={i:v for i,v in enumerate(values) if not -32768<=v<=32767}
    literals={}
    for name,row,helper in (('head.kind','kind','N5KindWeight'),('board.log_count','j','N5LogCountWeight'),
                            ('board.role1','n5_templates[32+row*4]','N5Role1Weight')):
        start=layout['offsets'][name];rows,width=layout['shapes'][name]
        table={i:v for i,v in overflow.items() if start<=i<start+rows*width}
        literals[name]=table
        if not table:continue
        marker=f'N4Weight({start}+{row}*{width}+i)'
        if source.count(marker)!=1:raise ValueError('Folded table boundary: '+name)
        source=source.replace(marker,f'{helper}({start}+{row}*{width}+i)')
        body=f'fixed {helper} (int index) {{\n'
        body+=f'    if(index>={min(table)} && index<={max(table)}) {{\n'
        body+=''.join(f'        if(index=={i}) {{ return N4FromRaw({v}); }}\n' for i,v in table.items())
        body+='    }\n    return N4Weight(index);\n}\n'
        source=f'fixed {helper} (int index);\n'+source+'\n'+body
    if sum(map(len,literals.values()))!=len(overflow):raise ValueError('Unexpected packed tensor overflow')
    for i in overflow:values[i]=0
    source=resize_weight_bounds(source,old_count,len(values))
    source=substitute(r'int\[\d+\]\[4096\] n4_weights;',f'int[{(len(values)+8191)//8192}][4096] n4_weights;',source)
    extra={'head.token.weight','head.readout.weight','head.global.weight','kind_head.weight','local_head.2.weight'}
    selected={n:s for n,s in layout['shapes'].items() if n.startswith('relations.') or n in extra}
    compiled,metadata=generate(values,layout['offsets'],selected)
    compiled=flatten_input(compiled);compiled+=span(compiled,metadata)
    if len(compiled.encode())>=12*1024*1024:raise ValueError('Engine kernel initialization budget exceeded')
    old=re.findall(r'include "(SC2NN/EntityDots-[a-f0-9]+)";',source)
    if len(old)!=1:raise ValueError('Expected one model kernel include')
    oldfile=old[0]+'.galaxy';kernel='SC2NN/EntityDots-'+digest[:12]+'.galaxy'
    source=source.replace(old[0],kernel[:-7])
    table_files={}
    if hero_tables is not None:
        table_name='SC2NN/EntityTables-'+hashlib.sha256(hero_tables.encode()).hexdigest()[:12]+'.galaxy'
        source=re.sub(r'^include "SC2NN/Entity(?:Economy|Descriptors|Tables)-[a-f0-9]+";\n','',source,flags=re.M)
        source=source.replace('include "'+kernel[:-7]+'";','include "'+kernel[:-7]+'";\ninclude "'+table_name[:-7]+'";',1)
        table_files[table_name]=hero_tables
    catalog_id='SC2NNScaleH'+digest[:12]
    source=substitute(r'UserDataGetString\("SC2NN[^\"]+",',f'UserDataGetString("{catalog_id}",',source)
    source=substitute(r'n4_compiledSum != \d+ \|\| n4_compiledWeightedSum != \d+',
        f'n4_compiledSum != {metadata["checksum"]} || n4_compiledWeightedSum != {metadata["weighted_checksum"]}',source)
    source=substitute(r'(BankValueSetFromString\(n4_bank,"status","checkpoint",")[a-f0-9]{64}("\);)',
        lambda m:m[1]+digest+m[2],source)
    bounds=[]
    for name,shape in layout['shapes'].items():
        if len(shape)==2 and name.endswith('weight'):
            offset=layout['offsets'][name];maximum=max(1,max(abs(v) for v in values[offset:offset+shape[0]*shape[1]]))
            bounds.append(f'    if(offset=={offset}) {{ return {maximum}; }}')
    source=replace(source,'N4Maximum','int N4Maximum (int offset) {\n'+'\n'.join(bounds)+'\nreturn 32768;\n}')
    for name in ('N4Decision','N4Run','N4Worker','N4OnReady'):
        if function_body(original,name)[2]!=function_body(source,name)[2]:raise ValueError('Native behavior changed: '+name)
    from .scheduler import alive_aware
    before_pacing=source
    source=alive_aware(source)
    pacing_changed=source!=before_pacing
    catalog=ET.Element('Catalog');user=ET.SubElement(catalog,'CUser',id=catalog_id)
    ET.SubElement(user,'Fields',Id='Data',Type='String');ET.SubElement(user,'Instances',Id='[Default]')
    for start in range(0,len(values),128):
        instance=ET.SubElement(user,'Instances',Id='B'+str(start//128))
        field=ET.SubElement(instance,'String',String=''.join(f'{v+32768:05d}' for v in values[start:start+128]))
        ET.SubElement(field,'Field',Id='Data')
    inventory=(mod/'(listfile)').read_text('utf8').replace(oldfile.replace('/','\\'),kernel.replace('/','\\'))
    if hero_tables is not None:
        inventory+='\n'+table_name.replace('/','\\')+'\n'
    includes=set(re.findall(r'include "([^\"]+)";',source))
    stale_tables=[p for p in (mod/'SC2NN').glob('Entity*.galaxy')
                  if re.fullmatch(r'Entity(?:Economy|Descriptors|Tables)-[a-f0-9]+\.galaxy',p.name)
                  and p.relative_to(mod).as_posix()[:-7] not in includes]
    stale_names={p.relative_to(mod).as_posix() for p in stale_tables}
    # Redeploying identical hero tables must not list the file twice; MPQ names are unique.
    inventory='\n'.join(dict.fromkeys(line for line in inventory.splitlines()
                                       if line and line.replace('\\','/') not in stale_names))+'\n'
    apply(mod,{'Base.SC2Data/GameData/SC2NNWeights.xml':ET.tostring(catalog,encoding='utf-8',xml_declaration=True).decode(),
               '(listfile)':inventory},report_path.with_suffix('.mod.patch'))
    (mod/kernel).write_text(compiled,encoding='utf8')
    for filename,body in table_files.items():(mod/filename).write_text(body,encoding='utf8')
    for path in stale_tables:path.unlink()
    if oldfile!=kernel:(mod/oldfile).unlink()
    config=(dev/'SC2NN/AIConfig.galaxy').read_text('utf8')
    config=substitute(r'c_sc2nnFrameComputeBudget = \d+;',f'c_sc2nnFrameComputeBudget = {budget};',config)
    config=substitute(r'// (?:当前权重|权重来源)：[^\n]+',f'// 当前权重：{digest}，更新 {state.get("update")}。',config)
    ranking=None
    removed_hero_registry=False
    if hero_evaluations is not None:
        import json
        from .lobby import evaluated_ranking,apply_preferences
        from .native_hero import identities
        symbols=json.loads((Path(__file__).resolve().parents[3]/'sc2shop/rules/analysis/symbols.json').read_text('utf8'))
        map_source=(dev/'MapScript.galaxy').read_text('utf-8-sig')
        labels=dict(line.split('=',1) for line in (dev/'zhCN.SC2Data/LocalizedData/GameStrings.txt').read_text('utf-8-sig').splitlines() if '=' in line)
        ranking=evaluated_ranking(json.loads(Path(hero_evaluations).read_text('utf-8-sig')),state['update'])
        source,config=apply_preferences(source,config,ranking,identities(map_source,symbols,labels),symbols,map_source)
        if 'void N5RegisterHeroes63 () {' in source:
            # The measured registry replaces the old sequential-rank helper.
            source=replace(source,'N5RegisterHeroes63','')
            source=source.replace('void N5RegisterHeroes63 ();\n','')
            removed_hero_registry=True
    declarations=set();duplicates=[]
    def declaration(match):
        if match[0] in declarations:
            duplicates.append(match[0].strip());return ''
        declarations.add(match[0]);return match[0]
    source=re.sub(r'^(?:void|bool|int|fixed|string) \w+ \([^\n{}]*\);\n',declaration,source,flags=re.M)
    changes={'SC2NN/V4.galaxy':source,'SC2NN/AIConfig.galaxy':config}
    from ..v4.difficulty_badge import install as install_difficulty_badge
    import json
    symbols=json.loads((Path(__file__).resolve().parents[3]/'sc2shop/rules/analysis/symbols.json').read_text('utf8'))
    presentation=(dev/'SC2NN/Difficulty.galaxy').read_text('utf8')
    changes['SC2NN/Difficulty.galaxy']=install_difficulty_badge(presentation,symbols,(dev/'MapScript.galaxy').read_text('utf-8-sig'))
    pattern=rb'((?:bnet:SC2NN[^<\x00]*?,)?file:Mods[\\/])SC2NN[^<\x00]*?\.SC2Mod'
    for name in ('DocumentInfo','DocumentHeader'):
        data,count=re.subn(pattern,lambda m:m[1]+mod_name.encode(),(dev/name).read_bytes())
        if count!=1:raise ValueError('Expected one weight Mod dependency: '+name)
        if name=='DocumentHeader':(dev/name).write_bytes(data)
        else:changes[name]=data.decode('utf8').replace('\r\n','\n')
    apply(dev,changes,report_path.with_suffix('.map.patch'))
    return dict(checkpoint_sha256=digest,source_checkpoint_sha256=state.get('source_sha256'),
                source_update=state.get('update'),layout=layout,exact_literals=literals,
                kernel_plan='attention-hot + span + flat input',kernels=metadata,
                mod_name=mod_name,compute_budget=budget,live_ai_scaled_pacing=True,difficulty_status_icon=True,
                hero_preferences=ranking,observation_round_cap=15,
                cleanup=dict(unused_sequential_hero_registry=removed_hero_registry,
                             duplicate_declarations=duplicates,unused_mod_tables=sorted(stale_names)),
                native_decision_and_scheduler_unchanged=not pacing_changed)
