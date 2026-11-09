"""Checksummed binary World banks; no filesystem access or host copies at reset."""
import ctypes as C
import hashlib
from pathlib import Path


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def schema(device):
    payload = Path(__file__).with_name('state.cuh').read_bytes()+device.metadata.header.encode()
    return hashlib.sha256(payload).hexdigest()


def bind(device):
    from .runtime import StaticTables, TrainingRules
    device.library.scenario_info.argtypes = [C.c_void_p,C.c_void_p,C.c_int,C.c_void_p]
    device.library.scenario_reset.argtypes = [C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_int,
        C.POINTER(StaticTables),C.POINTER(TrainingRules),C.c_float,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p]


def info(device, output=None):
    import torch
    bind(device)
    if output is None: output=torch.empty((device.batch,8),dtype=torch.int32,device=device.state.device)
    device.library.scenario_info(device.state.data_ptr(),output.data_ptr(),device.batch,device.stream())
    return output


class ScenarioReset:
    def __init__(self, device, path, sha256, probability=.2, cache_size=1024):
        import torch
        if not 0 < probability <= .2: raise ValueError('At least 80% of resets must start at round one')
        path=Path(path)
        if file_sha(path)!=sha256: raise ValueError('Scenario bank checksum changed')
        saved=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        self.reset_mode=saved.get('reset_mode','kerrigan-reserve')
        if self.reset_mode not in ('kerrigan-reserve','prepared'):raise ValueError('Unknown scenario reset mode')
        if saved['schema']!=schema(device): raise ValueError('Scenario World schema mismatch; recollect the bank')
        from .hero_scope import hero_mask
        source_profile=saved['source']['profile']
        if hero_mask(source_profile)&~device.rules.hero_mask:
            raise ValueError('Scenario hero scope exceeds the training scope')
        copies=device.metadata.arrays['templates'][:,9].copy()
        for key,value in source_profile['live_rules_effective']['pool_copies'].items():copies[int(key)]=value
        from sc2shop.native.card_bans import REMOVED_CARDS
        for index in REMOVED_CARDS:copies[index]=0
        if not torch.equal(torch.from_numpy(copies),device.tables['pool_copies'].cpu()):
            raise ValueError('Scenario card pool differs from training; recollect instead of changing stock silently')
        worlds=saved['worlds']
        if worlds.dtype!=torch.uint8 or worlds.ndim!=2 or worlds.shape[1]!=device.state_bytes or not len(worlds):
            raise ValueError('Invalid scenario bank shape')
        self.device=device;self.probability=probability;self.sha256=sha256
        if not worlds.is_contiguous():raise ValueError('Scenario bank must be contiguous for memory mapping')
        if cache_size<1:raise ValueError('Scenario cache must not be empty')
        self.host_bank=worlds
        self.staging=torch.empty((min(cache_size,len(worlds)),device.state_bytes),dtype=torch.uint8,pin_memory=True)
        self.bank=torch.empty_like(self.staging,device=device.state.device)
        self.copy_done=torch.cuda.Event()
        self.copy_pending=False
        self.stats=torch.zeros(4,dtype=torch.int64,device=device.state.device)
        bind(device)
        # Validate on GPU once, before graph capture/training, with the same predicates as collection.
        rows=torch.empty((len(self.bank),8),dtype=torch.int32,device=device.state.device)
        valid=torch.empty(len(self.bank),dtype=torch.bool,device=device.state.device)
        device.library.prepared_scene_valid.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p]
        for start in range(0,len(worlds),len(self.bank)):
            chunk=worlds[start:start+len(self.bank)];self.bank[:len(chunk)].copy_(chunk)
            device.library.scenario_info(self.bank.data_ptr(),rows.data_ptr(),len(chunk),device.stream())
            device.library.prepared_scene_valid(self.bank.data_ptr(),valid.data_ptr(),len(chunk),device.stream())
            eligible=valid[:len(chunk)] if self.reset_mode=='prepared' else (rows[:len(chunk),1]==6)&(rows[:len(chunk),2]==1)
            if not bool(eligible.all()):
                raise ValueError('Bank contains ineligible scenes')
        self.metadata={k:v for k,v in saved.items() if k!='worlds'}
        self.refresh()

    def refresh(self, indices=None):
        """One bounded host gather/upload per PPO rollout, never per reset."""
        import torch
        if self.copy_pending:self.copy_done.synchronize()
        self.indices=(torch.randint(len(self.host_bank),(len(self.bank),)) if indices is None else indices.cpu()).clone()
        torch.index_select(self.host_bank,0,self.indices,out=self.staging)
        self.bank.copy_(self.staging,non_blocking=True)
        self.copy_done.record();self.copy_pending=True

    def apply(self, reset=None, *, probability=None, selected=None, inject=0):
        d=self.device
        if self.reset_mode=='prepared':
            if inject:raise ValueError('Prepared scene banks must not receive Kerrigan injections')
            inject=-1
        d.library.scenario_reset(d.state.data_ptr(),self.bank.data_ptr(),len(self.bank),
            reset.data_ptr() if reset is not None else 0,d.batch,C.byref(d.arguments),C.byref(d.rules),
            self.probability if probability is None else probability,self.stats.data_ptr(),
            selected.data_ptr() if selected is not None else 0,inject,d.stream())

    def report(self):
        natural,scene,one,two=self.stats.tolist()
        return dict(reset_mode=self.reset_mode,bank_sha256=self.sha256,bank_count=len(self.host_bank),cache_count=len(self.bank),
                    gpu_cache_bytes=self.bank.numel(),pinned_staging_bytes=self.staging.numel(),probability=self.probability,
                    natural_resets=natural,scene_resets=scene,injected_one=one,injected_two=two)
