"""Read local SC2 installation through CascLib; export only rule data.

The game installation is opened read-only. Build CascLib in .tools first or
provide --dll. No asset downloads or changes to the installation are made.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path


class FindData(C.Structure):
    _fields_=[('name',C.c_char*260),('ckey',C.c_ubyte*16),('ekey',C.c_ubyte*16),
              ('tag',C.c_uint64),('size',C.c_uint64),('plain',C.c_void_p),
              ('id',C.c_uint32),('locale',C.c_uint32),('content',C.c_uint32),
              ('spans',C.c_uint32),('available',C.c_uint32),('name_type',C.c_int)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game',required=True,help='Local StarCraft II installation directory')
    p.add_argument('--dll',default='.tools/casc-build/libCascLib.dll')
    p.add_argument('--dll-dir',help='Optional directory containing CascLib dependent DLLs')
    p.add_argument('--output',default='dependencies/official')
    a=p.parse_args()
    if os.name!='nt':
        p.error('This CascLib DLL exporter requires Windows')
    if a.dll_dir:
        dll_dir=os.add_dll_directory(str(Path(a.dll_dir).resolve()))
    lib=C.WinDLL(str(Path(a.dll).resolve()),use_last_error=True)
    signatures={
        'CascOpenStorage':([C.c_char_p,C.c_uint32,C.POINTER(C.c_void_p)],C.c_bool),
        'CascCloseStorage':([C.c_void_p],C.c_bool),
        'CascFindFirstFile':([C.c_void_p,C.c_char_p,C.POINTER(FindData),C.c_char_p],C.c_void_p),
        'CascFindNextFile':([C.c_void_p,C.POINTER(FindData)],C.c_bool),
        'CascFindClose':([C.c_void_p],C.c_bool),
        'CascOpenFile':([C.c_void_p,C.c_char_p,C.c_uint32,C.c_uint32,C.POINTER(C.c_void_p)],C.c_bool),
        'CascGetFileSize64':([C.c_void_p,C.POINTER(C.c_uint64)],C.c_bool),
        'CascReadFile':([C.c_void_p,C.c_void_p,C.c_uint32,C.POINTER(C.c_uint32)],C.c_bool),
        'CascCloseFile':([C.c_void_p],C.c_bool)}
    for name,(args,result) in signatures.items():
        f=getattr(lib,name);f.argtypes=args;f.restype=result
    storage=C.c_void_p()
    if not lib.CascOpenStorage(str(Path(a.game)).encode(),0xffffffff,C.byref(storage)):
        raise OSError(C.get_last_error(),'Cannot open CASC storage')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    records=[]
    try:
        data=FindData()
        search=lib.CascFindFirstFile(storage,b'*',C.byref(data),None)
        if not search or search==C.c_void_p(-1).value: raise OSError('No CASC filenames')
        count=0
        try:
            while True:
                name=data.name.decode('utf-8').replace('\\','/')
                low=name.lower()
                selected=('/gamedata/' in low and low.endswith('.xml')) or low.endswith(('documentinfo','gamedata.xml','nativelib.galaxy','nativelib_h.galaxy','natives.galaxy'))
                selected=selected or ('/triggerlibs/gamedata/' in low and low.endswith('.galaxy'))
                if selected and low.startswith(('mods/','campaigns/')):
                    target=(out/name).resolve()
                    if out not in target.parents: raise ValueError('Unsafe CASC path')
                    rec={'path':name}
                    handle=C.c_void_p()
                    if lib.CascOpenFile(storage,data.name,0xffffffff,0,C.byref(handle)):
                        try:
                            size=C.c_uint64()
                            if not lib.CascGetFileSize64(handle,C.byref(size)): raise OSError('Cannot get file size')
                            if size.value>100_000_000: raise ValueError('Unexpected large rule file')
                            buf=C.create_string_buffer(size.value);read=C.c_uint32()
                            if not lib.CascReadFile(handle,buf,size.value,C.byref(read)) or read.value!=size.value:
                                rec['error']='Read failed: '+str(C.get_last_error())
                            else:
                                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(buf.raw)
                                rec.update(size=size.value,sha256=hashlib.sha256(buf.raw).hexdigest())
                        finally:lib.CascCloseFile(handle)
                    else:rec['error']='Open failed: '+str(C.get_last_error())
                    records.append(rec)
                count+=1
                if not lib.CascFindNextFile(search,C.byref(data)):break
        finally:lib.CascFindClose(search)
    finally:lib.CascCloseStorage(storage)
    (out/'manifest.json').write_text(json.dumps({'installation':a.game,'files':records},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Enumerated',count,'Exported',sum('error' not in x for x in records),'Errors',sum('error' in x for x in records),flush=True)
    print([x for x in records if 'error' in x][:10])


if __name__=='__main__':main()
