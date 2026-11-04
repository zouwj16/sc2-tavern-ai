"""One immutable CPU checkpoint in flight; finalization waits for publication."""
from concurrent.futures import ThreadPoolExecutor


def cpu_snapshot(value):
    return _cpu_snapshot(value,None)


def _cpu_snapshot(value,buffers):
    import torch
    devices=set();active=set()
    def copy(item,path=()):
        if isinstance(item, torch.Tensor):
            if item.is_cuda:
                # Queue all leaves on their current stream, then wait once.
                # Synchronous per-leaf copies serialize hundreds of tiny
                # parameters and Adam tensors before the large world snapshot.
                result=buffers.get(path) if buffers is not None else None
                if result is None or result.shape!=item.shape or result.dtype!=item.dtype or result.stride()!=item.stride():
                    result=torch.empty_like(item,device='cpu',pin_memory=True)
                if buffers is not None:buffers[path]=result;active.add(path)
                result.copy_(item.detach(),non_blocking=True)
                devices.add(item.device)
                return result
            return item.detach().to('cpu',copy=True)
        if isinstance(item, dict):return {k:copy(v,path+(k,)) for k,v in item.items()}
        if isinstance(item, (list,tuple)):return type(item)(copy(v,path+(i,)) for i,v in enumerate(item))
        return item
    snapshot=copy(value)
    # CPU consumers and the background writer must only see completed copies.
    for device in devices:torch.cuda.current_stream(device).synchronize()
    if buffers is not None:
        for path in buffers.keys()-active:del buffers[path]
    return snapshot


def write(path, snapshot):
    import torch
    temporary=path.with_suffix('.tmp')
    torch.save(snapshot, temporary)
    temporary.replace(path)


class CheckpointWriter:
    def __init__(self):
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='checkpoint')
        self.pending=None
        self.buffers={}

    def flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending=None

    def save(self,path,checkpoint):
        self.flush()
        # The previous file is complete before these private buffers are reused.
        # Keeping fixed world/model buffers avoids accumulating multi-GB pinned
        # allocator blocks as ownership moves through the serialization thread.
        snapshot=_cpu_snapshot(checkpoint,self.buffers)
        self.pending=self.executor.submit(write,path,snapshot)

    def close(self):
        try:self.flush()
        finally:
            self.executor.shutdown(wait=True)
            self.buffers.clear()
