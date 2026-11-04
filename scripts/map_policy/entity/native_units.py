"""Generate exact native unit coordinates from the checkpoint's dense vocabulary."""
import json
from pathlib import Path
from .bindings import vocabulary


def emit(tables,architecture):
    units=vocabulary(tables,architecture)
    if not 1<len(units)<255 or units[0]['source_id']!=0:
        raise ValueError('Expected the exact 241-column student vocabulary')
    rows=['void N5UnitRegistry () {']
    for row in units[1:]:
        rows.append('    DataTableSetInt(true,'+json.dumps('N5/unit/'+row['unit'])+','+str(row['index'])+');')
    rows.append('}')
    runtime=Path(__file__).with_name('native_units.galaxy.in').read_text('utf8')
    runtime=runtime.replace('241',str(len(units))).replace('240',str(len(units)-1))
    return runtime+'\n'+'\n'.join(rows)+'\n'
