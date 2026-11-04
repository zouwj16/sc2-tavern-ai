"""Compile the hot native modules in place and write native/data/native_backend.json.

    python scripts/build_native.py [--package DIR] [--toolchain DIR]

Cython 3.1.3 and a C compiler are required. The binaries are optional: without
them (and without the manifest) the same modules run as plain Python with
identical results. Game rules, RNG and state layout are untouched; the only
source changes are type declarations applied to temporary .pyx copies.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('structured_observation_v2', 'snapshot_copy')
CYTHON = '3.1.3'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise RuntimeError('Native source changed; update build_native.py: ' + old.strip())
    return code.replace(old, new)


def cython_source(name, code):
    if name == 'structured_observation_v2':
        # Typed buffer writes avoid NumPy scalar boxing. Bulk assignments and
        # signed_log stay in NumPy so float32 results are identical.
        anchor = '    def observe(self, env):\n'
        code = replace_once(code, anchor, anchor + '        cdef Py_ssize_t index, zone, slot, start, offset\n'
                            '        cdef float[:, :] local_buffer\n        cdef float[:] local\n')
        anchor = '        from .heroes import targets\n'
        code = replace_once(code, anchor, '        local_buffer = local_features\n' + anchor)
        code = code.replace('local = local_features[index]', 'local = local_buffer[index]')
        # A memoryview slice cannot be assigned a Python list directly.
        code = code.replace('local[1:6] =', 'local_features[index, 1:6] =')
        code = code.replace('local[6:10] =', 'local_features[index, 6:10] =')
    if name == 'snapshot_copy':
        # C recursion avoids a Python frame per state node; explicit CPython
        # recursion guards keep the safe failure on deep graphs.
        code = replace_once(code, 'def _clone(value, memo):', 'cdef object _clone_impl(object value, dict memo):')
        code = code.replace('for key, item in value.items():', 'for key, item in (<dict>value).items():')
        code += '''\n
cdef extern from "Python.h":
    int Py_EnterRecursiveCall(const char*) except -1
    void Py_LeaveRecursiveCall()

cdef object _clone(object value, dict memo):
    Py_EnterRecursiveCall(" while cloning environment state")
    try:
        return _clone_impl(value, memo)
    finally:
        Py_LeaveRecursiveCall()
'''
    return code


def clean(package):
    native = package/'native'
    for path in [*native.glob('*.so'), *native.glob('*.pyd'), native/'data/native_backend.json']:
        if path.exists(): path.unlink()


def build(package, toolchain=None):
    """Compile into ``package`` (an sc2shop directory) and return its verified manifest."""
    package = Path(package).resolve()
    native = package/'native'
    clean(package)
    if toolchain:
        sys.path.insert(0, str(Path(toolchain).resolve()))
    import Cython
    from Cython.Build import cythonize
    from setuptools import Extension
    from setuptools.dist import Distribution
    if Cython.__version__ != CYTHON:
        raise SystemExit(f'Cython {CYTHON} required, found {Cython.__version__}')
    with tempfile.TemporaryDirectory(prefix='sc2shop-native-') as work:
        work = Path(work)
        extensions, sources = [], {}
        for name in MODULES:
            original = native/f'{name}.py'
            pyx = work/f'{name}.pyx'
            pyx.write_text(cython_source(name, original.read_text('utf8')), encoding='utf8')
            sources[name] = sha(original)
            extensions.append(Extension('sc2shop.native.'+name, [str(pyx)],
                              extra_compile_args=['-O3', '-fno-fast-math'] if os.name != 'nt' else ['/O2', '/fp:precise']))
        extensions = cythonize(extensions, quiet=True, compiler_directives=dict(
            language_level=3, annotation_typing=False, infer_types=False, binding=True, boundscheck=True,
            wraparound=True, nonecheck=True, cdivision=False, overflowcheck=True))
        command = Distribution(dict(name='sc2shop-native', ext_modules=extensions)).get_command_obj('build_ext')
        command.build_lib = str(work/'lib')
        command.build_temp = str(work/'temp')
        command.ensure_finalized()
        command.run()
        modules = {}
        for output in map(Path, command.get_outputs()):
            name = output.name.split('.')[0]
            target = native/output.name
            shutil.copyfile(output, target)
            modules[name] = dict(binary=target.relative_to(package).as_posix(), sha256=sha(target),
                                 source_sha256=sources[name])
    if sorted(modules) != sorted(MODULES):
        clean(package)
        raise SystemExit('Build produced unexpected modules: ' + ', '.join(sorted(modules)))
    manifest = dict(format_version=1, cache_tag=sys.implementation.cache_tag,
                    soabi=sysconfig.get_config_var('SOABI'), cython=Cython.__version__,
                    modules={name: modules[name] for name in MODULES})
    (native/'data/native_backend.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    sys.path.insert(0, str(package.parent))
    from sc2shop.native.compiled_backend import verify_native_backend
    verify_native_backend(package)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--package', type=Path, default=ROOT/'sc2shop', help='sc2shop directory to build in place')
    parser.add_argument('--toolchain', type=Path, help='directory containing Cython, prepended to sys.path')
    parser.add_argument('--clean', action='store_true', help='remove binaries and manifest, then exit')
    args = parser.parse_args()
    if args.clean:
        clean(args.package.resolve())
        return
    print(json.dumps(build(args.package, args.toolchain), indent=2))


if __name__ == '__main__':
    main()
