"""Update existing editable sampler defaults without replacing any GUI nodes."""
import math
import re
import xml.etree.ElementTree as ET

FIELDS={'first_round':'SC2NNDifficultyFirstRound','max_changes':'SC2NNDifficultyMaxChanges',
        'candidates':'SC2NNDifficultyCandidates','log_floor':'SC2NNDifficultyLogFloor',
        'temperature':'SC2NNDifficultyTemperature'}


def rewrite(triggers,source,settings):
    if set(settings)!=set(FIELDS):raise ValueError('All five sampler settings are required')
    for key,value in settings.items():
        if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('Invalid sampler setting')
    for key in ('first_round','max_changes','candidates'):
        if type(settings[key]) is not int:raise ValueError('Integer sampler setting required')
    if (settings['first_round']<3 or not 1<=settings['max_changes']<=64
            or not 2<=settings['candidates']<=18 or settings['log_floor']>0 or settings['temperature']<=0):
        raise ValueError('Sampler settings exceed protected rounds or runtime limits')
    root=ET.fromstring(triggers);nodes={(x.get('Type'),x.get('Id')):x for x in root.findall('Element')}
    variables={x.findtext('Identifier'):x for x in root.findall('Element') if x.get('Type')=='Variable'}
    text=triggers.decode('utf8');changed=[]
    for key,identifier in FIELDS.items():
        variable=variables[identifier];ref=variable.find('Value')
        if ref.get('Library'):raise ValueError('Sampler default unexpectedly belongs to a library')
        param=nodes[(ref.get('Type'),ref.get('Id'))]
        if param.tag!='Element' or param.get('Type')!='Param' or param.find('Value') is None:
            raise ValueError('Expected an existing literal sampler default')
        literal=str(settings[key]) if key in ('first_round','max_changes','candidates') else str(float(settings[key]))
        pattern=rf'(<Element\b(?=[^>]*\bType="Param")(?=[^>]*\bId="{param.get("Id")}")[^>]*>)([\s\S]*?)(</Element>)'
        def update(match):
            body,count=re.subn(r'(<Value>)[^<]+(</Value>)',lambda m:m[1]+literal+m[2],match[2])
            if count!=1:raise ValueError('Ambiguous sampler literal')
            return match[1]+body+match[3]
        text,count=re.subn(pattern,update,text)
        if count!=1:raise ValueError('Ambiguous local sampler parameter')
        source,count=re.subn(rf'(?m)^([ \t]*gv_{identifier} = )[^;\r\n]+(;)',lambda m:m[1]+literal+m[2],source)
        if count!=1:raise ValueError('Sampler global initialization changed')
        changed.append(dict(setting=key,identifier=identifier,param_id=param.get('Id'),
                            old=param.findtext('Value'),new=literal))
    from .trigger_graph import check
    audit=check(triggers,text.encode('utf8'))
    return text,source,dict(settings=settings,defaults=changed,trigger_references=audit)


def install(dev,settings,patch):
    import subprocess
    before={name:(dev/name).read_bytes().decode('utf8') for name in ('Triggers','MapScript.galaxy')}
    text,source,report=rewrite(before['Triggers'].encode('utf8'),before['MapScript.galaxy'],settings)
    # Literal edits keep every line boundary. Build small hunks directly instead
    # of matching repetitive million-line XML or normalizing its CRLF endings.
    parts=[]
    def line(prefix,value):
        parts.append(prefix+value)
        if not value.endswith('\n'):parts.append('\n\\ No newline at end of file\n')
    for name,new in {'Triggers':text,'MapScript.galaxy':source}.items():
        old_lines=before[name].splitlines(True);new_lines=new.splitlines(True)
        if len(old_lines)!=len(new_lines):raise ValueError('Sampler edit changed line structure')
        indices=[i for i,(old,new) in enumerate(zip(old_lines,new_lines)) if old!=new]
        if not indices:continue
        parts.extend([f'--- a/{name}\n',f'+++ b/{name}\n'])
        groups=[]
        for i in indices:
            start=max(0,i-3);end=min(len(old_lines),i+4)
            if groups and start<=groups[-1][1]:groups[-1][1]=end
            else:groups.append([start,end])
        for start,end in groups:
            parts.append(f'@@ -{start+1},{end-start} +{start+1},{end-start} @@\n')
            for i in range(start,end):
                if old_lines[i]==new_lines[i]:line(' ',old_lines[i])
                else:
                    line('-',old_lines[i]);line('+',new_lines[i])
    patch.write_bytes(''.join(parts).encode('utf8'))
    if parts:
        subprocess.run(['git','apply','--unsafe-paths','--directory',dev.resolve().as_posix(),str(patch.resolve())],check=True)
    if any((dev/name).read_bytes()!=new.encode('utf8') for name,new in {'Triggers':text,'MapScript.galaxy':source}.items()):
        raise ValueError('Sampler patch changed bytes beyond the selected literals')
    return report
