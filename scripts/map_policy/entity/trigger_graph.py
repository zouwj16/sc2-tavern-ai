"""Linear scoped graph audit for changes to editor-owned nodes."""
from collections import Counter
import xml.etree.ElementTree as ET


def index(raw):
    root=ET.fromstring(raw);nodes=Counter();refs=Counter()
    for scope in [root]+list(root.findall('Library')):
        library=scope.get('Id','')
        for node in scope.findall('Element'):
            nodes[(library,node.get('Type'),node.get('Id'))]+=1
        for parent in [scope.find('Root')]+list(scope.findall('Element')):
            if parent is None:continue
            for ref in parent.iter():
                if ref is parent or ref.tag=='Element' or not ref.get('Type') or not ref.get('Id'):continue
                refs[(ref.get('Library',library),ref.get('Type'),ref.get('Id'))]+=1
    return nodes,refs


def check(before,after):
    old,oldrefs=index(before);new,refs=index(after)
    added=set(new)-set(old)
    removed=set(old)-set(new)
    duplicates=[k for k,n in new.items() if n>1 and n>old[k]]
    dangling=[k for k in refs if k[0]=='' and k not in new and (k in old or refs[k]>oldrefs[k])]
    orphaned=[k for k in new if k[1] in ('Param','FunctionCall') and refs[k]==0
              and (k in added or oldrefs[k]>0)]
    shared=[k for k in new if k[1] in ('Param','FunctionCall') and refs[k]>1 and refs[k]>oldrefs[k]]
    if removed or duplicates or dangling or orphaned or shared:
        raise ValueError(dict(removed=list(removed),duplicates=duplicates,dangling=dangling,orphaned=orphaned,shared=shared))
    return dict(added=len(added),removed=0,new_duplicates=0,new_dangling=0,new_orphaned=0,
                existing_unreferenced=sum(k[1] in ('Param','FunctionCall') and refs[k]==0 for k in old))
