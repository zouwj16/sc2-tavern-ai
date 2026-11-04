"""Remove unreachable legacy neural kernels, keeping the native map bridge."""
from collections import Counter
import re
from ..v4.adapters.source import functions


def prune(source,compiled):
    definitions=functions(source)
    boundary=definitions['N4LoadBlock'][0]
    # Everything in the loader, diagnostics, bridge and new actor stays a root.
    # Only the old numeric implementation before the loader may be removed.
    candidates={name for name,(start,_,_) in definitions.items() if start<boundary and name.startswith('N4')}
    reachable=set(definitions)-candidates
    pending=list(reachable)
    while pending:
        name=pending.pop()
        # Include quoted callbacks such as TriggerCreate("N4Worker").
        references=set(re.findall(r'\bN[45]\w+\b',definitions[name][2]))&definitions.keys()
        for target in references-reachable:reachable.add(target);pending.append(target)
    removed=sorted(candidates-reachable)
    for name in sorted(removed,key=lambda n:definitions[n][0],reverse=True):
        start,end,_=definitions[name];source=source[:start]+source[end:]
    for name in removed:
        source=re.sub(r'^(?:void|bool|int|fixed|string|text) '+name+r'\s*\([^\n;{}]*\);\n','',source,flags=re.M)
    # Globals used only by deleted kernels have no remaining references. Keep
    # all bridge buffers and anything referenced by specialized Mod kernels.
    counts=Counter(re.findall(r'\bn[45]_\w+\b',source+'\n'+compiled))
    globals_removed=[]
    pattern=r'^(?:int|fixed|bool|string)(?:\[\d+\])* (n[45]_\w+)(?:\s*=\s*[^;\n]+)?;\n'
    def discard(match):
        if counts[match[1]]==1:
            globals_removed.append(match[1]);return ''
        return match[0]
    source=re.sub(pattern,discard,source,flags=re.M)
    return source,dict(functions=removed,globals=globals_removed)
