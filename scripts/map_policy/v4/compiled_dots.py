"""Generate exact Q12 dot products specialized to immutable deployment weights."""
import hashlib
import struct


def generate(values, offsets, shapes, adaptive_batches=False, max_activation_raw=65535):
    if max_activation_raw not in (32767,65535):raise ValueError('Unsupported activation bound')
    if adaptive_batches and max_activation_raw!=65535:raise ValueError('Adaptive batches require the original bound')
    weight_l1_bound=32767 if max_activation_raw==65535 else 65535
    parts = []
    dispatch = []
    groups = {}
    emitted = 0
    matrices = []
    for name, shape in shapes.items():
        if len(shape) != 2 or not (name.endswith('weight') or name.startswith('sequence.weight_')):
            continue
        if name in ('unit.weight', 'template.weight', 'hero_embedding.weight'):
            continue
        if name == 'action_head.0.weight':
            assert shape == [96, 304]
            for part, width in enumerate((96, 96, 96, 16)):
                matrices.append((name+'.part'+str(part), shape[0], width, offsets[name]+part*96, 304))
        else:
            matrices.append((name, shape[0], shape[1], offsets[name], shape[1]))
    for name, rows, columns, offset, stride in matrices:
        function = 'N4CompiledMatrix' + str(len(dispatch))

        def leaf(row):
            nonlocal emitted
            weights = values[offset+row*stride:offset+row*stride+columns]
            assert len(weights) == columns
            batches, batch, absolute = [], [], 0
            for column, weight in enumerate(weights):
                if not weight:
                    continue
                if abs(weight) > 32767:
                    raise ValueError('Compiled path requires signed int16 weights')
                if absolute+abs(weight) > weight_l1_bound:
                    batches.append(batch)
                    batch, absolute = [], 0
                batch.append((column, weight))
                absolute += abs(weight)
            if batch:
                batches.append(batch)
            code = 'n4_dotWhole=bias;n4_dotRemainder=0;\n'
            if adaptive_batches:code+='sum=0;\n'
            for index,batch in enumerate(batches):
                code += ('sum+=' if adaptive_batches else 'sum=') + '+'.join('(%d*n4_input[%d])' % (w, c) for c, w in batch) + ';\n'
                flush='n4_dotWhole+=sum/4096;n4_dotRemainder+=sum%4096;'
                if adaptive_batches:
                    flush+='sum=0;'
                    # Each base batch has L1 <= 32767. Four batches at raw
                    # inputs <= 16383, or two at <= 32767, remain int32-safe.
                    if index%4!=3 and index!=len(batches)-1:
                        limit=16383 if index%4==1 else 32767
                        flush=f'if(n4_inputMaximum>{limit}){{'+flush+'}'
                code += flush+'\n'
            emitted += len(weights)
            return code

        row_functions = []
        for row in range(rows):
            row_functions.append('void %sRow%d(int bias){int sum;\n%s}\n' % (function, row, leaf(row)))

        def tree(low, high):
            if high-low == 1:
                return '%sRow%d(bias);' % (function, low)
            middle = (low+high)//2
            return ('if(row<%d){\n%s}else{\n%s}\n'
                    % (middle, tree(low, middle), tree(middle, high)))
        parts.extend(row_functions)
        parts.append('void %s(int row,int bias){\n%s}\n' % (function, tree(0, rows)))
        dispatch.append('if(count==%d && offset>=%d && offset<%d && (offset-%d)%%%d==0){%s((offset-%d)/%d,bias);return true;}\n'
                        % (columns, offset, offset+rows*stride, offset, stride, function, offset, stride))
        key = name.split('.part')[0]
        group = groups.setdefault(key, dict(offset=offset, branches=[]))
        group['branches'].append(dispatch[-1])
    ordered = sorted(groups.values(), key=lambda item: item['offset'])

    def select(low, high):
        if high-low == 1:
            return ''.join(ordered[low]['branches'])+'return false;\n'
        middle = (low+high)//2
        return 'if(offset<%d){\n%s}else{\n%s}\n' % (ordered[middle]['offset'],
                                                    select(low, middle), select(middle, high))
    if not ordered:
        raise ValueError('No eligible matrices')
    parts.append('bool N4CompiledDot(int offset,int count,int bias){\n'
                 f'if(n4_inputMaximum>{max_activation_raw}){{return false;}}\n' + select(0, len(ordered)) + '}\n')
    code = ''.join(parts)
    metadata = dict(matrices=len(dispatch), coefficients=emitted, source_bytes=len(code.encode()),
                    raw_weights_sha256=hashlib.sha256(struct.pack('<%di' % len(values), *values)).hexdigest(),
                    max_activation_raw=max_activation_raw, batch_weight_l1_bound=weight_l1_bound,
                    adaptive_batches=adaptive_batches,
                    kernels=[dict(name=n, rows=r, columns=c, offset=o, stride=s)
                             for n, r, c, o, s in matrices],
                    checksum=sum(v+32768 for v in values) % 1000003,
                    weighted_checksum=sum((v+32768)*((i % 1024)+1) for i, v in enumerate(values)) % 1000033)
    return code, metadata


def install(runtime, metadata=None):
    marker = 'void N4DotParts (int offset, int count, int bias) {'
    assert runtime.count(marker) == 1 and 'N4CompiledDot' not in runtime
    runtime = runtime.replace(marker, 'include "SC2NN/CompiledDots";\n' + marker)
    marker = '    while (i < count) {'
    # Restrict this replacement to the existing dot-product function.
    from .adapters.source import function_body
    start, end, dot = function_body(runtime, 'N4DotParts')
    assert dot.count(marker) == 1
    dot = dot.replace(marker, '    if (N4CompiledDot(offset,count,bias)) { return; }\n' + marker)
    runtime = runtime[:start] + dot + runtime[end:]
    if metadata is not None:
        start, end, loader = function_body(runtime, 'N4LoadBlock')
        marker = '        n4_weights[n4_loaded/4096][n4_loaded%4096] = '
        lines = loader.splitlines(keepends=True)
        matching = [i for i, line in enumerate(lines) if line.startswith(marker)]
        assert len(matching) == 1
        lines.insert(matching[0]+1, '''
        n4_compiledSum = (n4_compiledSum+n4_weights[n4_loaded/4096][n4_loaded%4096]+32768)%1000003;
        n4_compiledWeightedSum = (n4_compiledWeightedSum+(n4_weights[n4_loaded/4096][n4_loaded%4096]+32768)*((n4_loaded%1024)+1))%1000033;
''')
        runtime = runtime[:start] + ''.join(lines) + runtime[end:]
        start, end, tick = function_body(runtime, 'N4LoadTick')
        marker = '        n4_ready = true;'
        assert tick.count(marker) == 1
        tick = tick.replace(marker, '''
        if (n4_compiledSum != %d || n4_compiledWeightedSum != %d) {
            N4Fail("compiled weights mismatch");
            TimerPause(n4_loadTimer,true); N4Status(-1); return true;
        }
''' % (metadata['checksum'], metadata['weighted_checksum']) + marker)
        runtime = runtime[:start] + tick + runtime[end:]
        runtime = 'int n4_compiledSum=0;\nint n4_compiledWeightedSum=0;\n' + runtime
    return runtime
