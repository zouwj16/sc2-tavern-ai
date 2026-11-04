"""Build Mod-side descriptor constants from an explicitly frozen source table."""
import hashlib
from pathlib import Path
import numpy as np


def encode(array,unit_ids):
    if array.dtype!=np.float32 or array.ndim!=2 or array.shape[1]!=32 or not np.isfinite(array).all():
        raise ValueError('Expected finite float32 descriptors with 32 columns')
    if not 1<len(unit_ids)<255 or unit_ids[0]!=0 or len(set(unit_ids))!=len(unit_ids):
        raise ValueError('Exact checkpoint unit vocabulary required')
    selected=array[np.asarray(unit_ids,dtype=np.int64)]
    # Bounds prove Q20 approximate sums and remainder accumulation fit int32
    # for the native/training card limit of 200, including mixed signs.
    if np.max(np.abs(selected))>=2 or np.any(selected[0]):
        raise ValueError('Descriptor scale outside the reviewed int32 bounds')
    values=np.rint(selected.astype(np.float64)*(1<<24)).astype(np.int32)
    lines=[];pages=[]
    flat=values.reshape(-1)
    for start in range(0,len(flat),256):
        name='N5DescriptorPage'+str(start//256);pages.append(name)
        lines.append('void '+name+' () {')
        for index in range(start,min(start+256,len(flat))):
            lines.append(f'    n5_descriptorWeights[{index//32}][{index%32}]={int(flat[index])};')
        lines.append('}')
    lines+=['void N5DescriptorRegistry () {']+['    '+name+'();' for name in pages]+['}']
    return '\n'.join(lines)+'\n',dict(source_array_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
        selected_q24_sha256=hashlib.sha256(values.tobytes()).hexdigest(),values=values.size,
        storage='paired weight Mod',quantization_bits=24)


def runtime():
    return Path(__file__).with_name('descriptors.galaxy.in').read_text('utf8')
