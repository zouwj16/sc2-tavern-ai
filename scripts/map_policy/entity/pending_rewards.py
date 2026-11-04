"""Install the exact pending-reward input and its cache identity into Galaxy."""
import re
from scripts.map_policy.v4.adapters.source import function_body


def install(source):
    if 'bool N5ReadPendingRewards (int player) {' in source:return source
    body=function_body(source,'N4RewardContext')[2]
    body=body.replace('N4RewardContext','N5ReadPendingRewards',1)
    body=body.replace('    int timing=0;', '    int timing=0;\n    int q=59;\n    int remaining;')
    body=body.replace('    while(timing<2)', '    while(q<459) { n5_templates[q]=0;q+=1; }\n    while(timing<2)',1)
    body=body.replace('                N4Append(N4TemplateToken(model),1.0,3);',
        '                q=59+(timing*40+i-1)*5;\n'
        '                remaining=N4Between(value,"(",")");\n'
        '                if(remaining<0) { n4_adapterError="negative reward wait";return false; }\n'
        '                n5_templates[q]=model;n5_templates[q+1]=remaining;\n'
        '                n5_templates[q+2]=timing+1;n5_templates[q+3]=serial;\n'
        '                n5_templates[q+4]=gv_e59B9EE59088E695B0+remaining;')
    body=re.sub(r'N4Append\([^;]+;', '', body)
    source='bool N5ReadPendingRewards (int player);\nfixed[32] n5_rewardSum;\nfixed[128] n5_rewardContext;\n'+source+'\n'+body+'\n'
    source=source.replace('int[59] n5_templates;', 'int[459] n5_templates;')
    for name in ('n5_saved_templates','n5_resultTemplates'):
        source=source.replace('[59] '+name, '[459] '+name)
    for name in ('N5SaveDecisionInput','N5SameDecisionInput','N5ResultEqual','N5ResultStore'):
        try:start,end,old=function_body(source,name)
        except ValueError:continue
        source=source[:start]+old.replace('i<59','i<459')+source[end:]
    start,end,old=function_body(source,'N5ReadNativeObservation')
    needle='bool N5ReadNativeObservation (int player) {'
    assert needle in old
    source=source[:start]+old.replace(needle,needle+'\n    if(!N5ReadPendingRewards(player)) { return false; }',1)+source[end:]
    start,end,old=function_body(source,'N5TokenKey')
    needle='while(i<390) { key+=IntToString(N4Raw(n5_features[i]))+",";i+=1; }'
    assert needle in old
    extra='\n        i=59;while(i<459) { if(n5_templates[i]!=0) { key+="r"+IntToString(i)+"="+IntToString(n5_templates[i])+","; }i+=1; }'
    source=source[:start]+old.replace(needle,needle+extra,1)+source[end:]
    return source
