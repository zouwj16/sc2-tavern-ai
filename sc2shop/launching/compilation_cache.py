"""Repair interrupted cache writes before JAX's bounded LRU scans the folder."""
from pathlib import Path
import os


def repair_metadata(folder):
    folder=Path(folder)
    if not folder.is_dir():return dict(repaired=[],lock_busy=False)
    from filelock import FileLock,Timeout
    repaired=[]
    try:
        # Use the same lock path and protocol as installed JAX LRUCache.
        with FileLock(folder/'.lockfile',timeout=10):
            for cache in sorted(folder.glob('*-cache')):
                atime=cache.with_name(cache.name[:-len('-cache')]+'-atime')
                if atime.exists():continue
                timestamp=cache.stat().st_mtime_ns
                temporary=atime.with_name(atime.name+'.repair-tmp')
                temporary.write_bytes(timestamp.to_bytes(8,'little'))
                os.replace(temporary,atime)
                repaired.append(cache.name)
    except Timeout:
        return dict(repaired=repaired,lock_busy=True)
    return dict(repaired=repaired,lock_busy=False)
