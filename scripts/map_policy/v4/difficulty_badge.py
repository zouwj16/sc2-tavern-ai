"""Reuse the map's native passive-status icons after difficulty voting closes."""
from pathlib import Path
from .adapters.source import function_body,resolve_identifiers


def install(presentation,symbols,map_source):
    if 'void N4DifficultyShowBadge () {' in presentation:return presentation
    helper=resolve_identifiers(Path(__file__).with_suffix('.galaxy.in').read_text('utf8'),symbols,map_source)
    start,end,body=function_body(presentation,'N4DifficultyDestroyPanels')
    needle='    UIDisplayMessage(PlayerGroupAll(), c_messageAreaSubtitle,'
    if body.count(needle)!=1:raise ValueError('Difficulty result presentation hook changed')
    body=body.replace(needle,'    N4DifficultyShowBadge();\n'+needle,1)
    return presentation[:start]+helper+'\n'+body+presentation[end:]
