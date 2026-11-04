"""Dispatch a whole bounded matrix slice once, using existing exact Mod rows."""
import re


def flatten_input(compiled):
    """Load an input row once into scalars, avoiding indexed reads per MAC."""
    if 'n5_flatInput' in compiled:raise ValueError('Already flattened')
    columns=sorted({int(m) for m in re.findall(r'n4_input\[(\d+)\]',compiled)})
    if not columns:raise ValueError('No compiled inputs')
    width=max(columns)+1
    declarations=''.join(f'int n5_flatInput{i};\n' for i in range(width))
    loader='void N5LoadCompiledInput (int count) {\n'
    for i in range(width):
        if i in (128,256):loader+=f'    if(count<={i}) {{ return; }}\n'
        loader+=f'    n5_flatInput{i}=n4_input[{i}];\n'
    loader+='}\n'
    return declarations+loader+re.sub(r'n4_input\[(\d+)\]',lambda m:'n5_flatInput'+m[1],compiled)


def generate(compiled,metadata):
    if 'N5CompiledSpan' in compiled:raise ValueError('Already installed')
    kernels=metadata['kernels'];parts=[];dispatch=[];available=[]
    # This include follows the runtime's weight/rounding helpers, so those
    # functions are already declared here; avoid redundant trailing declarations.
    for index,k in enumerate(kernels):
        matrix='N4CompiledMatrix'+str(index)
        if not re.search(r'void '+matrix+r'\(int row,int bias\)',compiled):
            raise ValueError('Compiled matrix inventory differs')
        condition=f'n4_weightOffset=={k["offset"]} && n4_inputSize=={k["columns"]} && n4_end<={k["rows"]}'
        available.append(f'(offset=={k["offset"]} && inputs=={k["columns"]})')
        parts.append(f'''void N5CompiledSpan{index} () {{
    int i=n4_start;int bias;
    while(i<n4_end && !n4_failed) {{
        bias=0;if(n4_biasOffset>=0) {{ bias=N4WeightRaw(n4_biasOffset+i); }}
        {matrix}(i,bias);
        n4_work[n4_destination][n4_row*n4_outputSize+i]=N4FromRaw(N4Finish(n4_dotWhole,n4_dotRemainder));
        i+=1;
    }}
}}
''')
        dispatch.append(f'    if({condition}) {{ N5CompiledSpan{index}();return true; }}')
    parts.append('bool N5CompiledMatrixAvailable (int offset,int inputs) { return '+' || '.join(available)+'; }\n')
    bound=metadata.get('max_activation_raw',65535)
    parts.append(f'bool N5CompiledSpan () {{\n    if(n4_inputMaximum>{bound}) {{ return false; }}\n'+
                 '\n'.join(dispatch)+'\n    return false;\n}\n')
    return '\n'+''.join(parts)
