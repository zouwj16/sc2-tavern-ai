"""Exact integer economic values in the frozen policy's unit-count order."""
import hashlib
import numpy as np


def encode(values, unit_ids):
    values=np.asarray(values)
    ids=np.asarray(unit_ids,dtype=np.int64)
    if values.dtype!=np.float32 or values.ndim!=1 or not np.isfinite(values).all():
        raise ValueError('Expected finite float32 economic table')
    if not 1<len(ids)<255 or ids[0]!=0 or len(set(ids.tolist()))!=len(ids) or ids.min()<0 or ids.max()>=len(values):
        raise ValueError('Exact frozen unit vocabulary required')
    selected=values[ids]
    # Every partial sum is an exact float32 integer under the 200-unit limit.
    # Therefore count multiplication/reordering has exactly the GPU sum value.
    if np.any(selected<0) or np.any(selected!=np.rint(selected)) or selected[0]!=0 or float(selected.max())*200>=2**24:
        raise ValueError('Economic table cannot use exact integer accumulation')
    ints=selected.astype(np.int32)
    code='void N5EconomicRegistry () {\n'+''.join(f'    n5_unitEconomic[{i}]={int(v)};\n' for i,v in enumerate(ints))+'}\n'
    return code,dict(source_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
        selected_sha256=hashlib.sha256(ints.tobytes()).hexdigest(),unit_count=len(ids),
        maximum_unit_value=int(ints.max()),maximum_sum=int(ints.max())*200,
        exact_float32_sum=True)
