"""Lossless append-only decision history; GPU learning reads bounded batches.

Unlike a reservoir or FIFO, every admitted decision remains addressable. Records
keep their original dtypes on disk; mmap lets the OS cache them without placing
the entire history in GPU memory. Checkpoints identify immutable file prefixes.
"""
import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .distillation_sampling import phase_counts


class ResidentCache:
    """Bound host RAM only; eviction never removes disk history or sampling IDs."""
    def __init__(self, max_bytes):
        self.limit, self.bytes = int(max_bytes), 0
        self.records = OrderedDict()

    def put(self, key, records):
        if records.nbytes > self.limit:
            return
        while self.records and self.bytes+records.nbytes > self.limit:
            _, old = self.records.popitem(last=False)
            self.bytes -= old.nbytes
        self.records[key] = records
        self.bytes += records.nbytes

    def get(self, key):
        return self.records.get(key)


class HistoryBucket:
    def __init__(self, path, cache=None):
        self.path = Path(path)
        self.dtype = None
        self.count = self.seen = self.last_added = 0
        self.digest = hashlib.sha256()
        self.cache, self.chunks = cache, []

    def __len__(self):
        return self.count

    def add(self, arrays):
        dtype = np.dtype([(f'f{i}', a.dtype, a.shape[1:]) for i, a in enumerate(arrays)])
        if self.dtype is not None and dtype != self.dtype:
            raise ValueError('History row schema changed')
        self.dtype = dtype
        records = np.empty(len(arrays[0]), dtype=dtype)
        for i, a in enumerate(arrays):
            records[f'f{i}'] = a
        payload = memoryview(records).cast('B')
        with self.path.open('ab') as stream:
            stream.write(payload)
        self.digest.update(payload)
        self.chunks.append((self.count,len(records)))
        if self.cache is not None:
            self.cache.put((str(self.path),self.count),records)
        self.last_added = len(records)
        self.count += len(records)
        self.seen += len(records)

    def take(self, count, rng):
        if not 0 < count <= self.count:
            raise ValueError('Not enough distinct decisions in full history')
        indices = rng.choice(self.count, count, replace=False)
        selected = np.empty(count,dtype=self.dtype)
        starts=np.asarray([start for start,_ in self.chunks])
        chunk_ids=np.searchsorted(starts,indices,side='right')-1
        for chunk_id in np.unique(chunk_ids):
            start, size=self.chunks[chunk_id]
            positions=np.flatnonzero(chunk_ids==chunk_id)
            records=None if self.cache is None else self.cache.get((str(self.path),start))
            if records is None:
                records=np.memmap(self.path,mode='r',dtype=self.dtype,offset=start*self.dtype.itemsize,shape=(size,))
            selected[positions]=records[indices[positions]-start]
            del records
        return tuple(np.ascontiguousarray(selected[name]) for name in self.dtype.names)

    def snapshot(self):
        return dict(path=str(self.path.resolve()), count=self.count,
                    dtype=None if self.dtype is None else self.dtype.descr,
                    bytes=0 if self.dtype is None else self.count*self.dtype.itemsize,
                    sha256=self.digest.hexdigest(),chunks=self.chunks.copy())

    def restore(self, saved):
        if not saved['count']:
            return
        if self.path.exists():
            raise ValueError('Full-history restore needs a new output directory')
        self.dtype = np.dtype([(x[0], x[1], tuple(x[2])) if len(x)==3 else tuple(x) for x in saved['dtype']])
        remaining = saved['bytes']
        if remaining != saved['count']*self.dtype.itemsize:
            raise ValueError('History prefix length disagrees with row count')
        with Path(saved['path']).open('rb') as source, self.path.open('wb') as dest:
            while remaining:
                block = source.read(min(16*2**20, remaining))
                if not block:
                    raise ValueError('Checkpoint history prefix is truncated')
                dest.write(block)
                self.digest.update(block)
                remaining -= len(block)
        if self.digest.hexdigest() != saved['sha256']:
            raise ValueError('Checkpoint history prefix checksum differs')
        self.count = self.seen = saved['count']
        self.chunks=[tuple(entry) for entry in saved['chunks']]
        if sum(n for _,n in self.chunks)!=self.count:
            raise ValueError('History chunk counts differ')


class HistoryStrata:
    def __init__(self, root, name, cache):
        self.buckets = [HistoryBucket(root/f'{name}-{i}.bin',cache) for i in range(6)]

    def __len__(self):
        return sum(map(len, self.buckets))

    @property
    def seen(self):
        return sum(b.seen for b in self.buckets)

    @property
    def last_added(self):
        return sum(b.last_added for b in self.buckets)


class FullHistoryReplay:
    def __init__(self, root, max_bytes, seed=20261028, cache_bytes=128*2**30):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.max_bytes = int(max_bytes)
        if self.max_bytes <= 0:
            raise ValueError('Full history needs a positive disk safety budget')
        self.cache=ResidentCache(cache_bytes)
        self.teacher = HistoryStrata(self.root, 'teacher',self.cache)
        self.correction = HistoryStrata(self.root, 'correction',self.cache)
        self.rows_seen = self.bytes = 0
        self.rng = np.random.default_rng(seed)
        self.last_sample = {}
        self.device = None

    def add(self, data, teacher):
        import torch
        self.device = data[0].device
        ids = torch.arange(self.rows_seen, self.rows_seen+len(data[0]), device=self.device)
        valid = data[3].sum(-1) > 1
        rounds = torch.expm1(data[0][:, 0].float()*5).round().long()
        phase = ((rounds-1)//5).clamp(0, 2)
        frozen = data[4].argmax(-1) == 3
        # Only this same admission filter is used by the FIFO control.
        needed = int(valid.sum())*sum(x[0].numel()*x.element_size() for x in (*data, ids))
        if self.bytes+needed > self.max_bytes:
            raise ValueError('Full-history disk budget reached; refusing to discard samples')
        self.rows_seen += len(data[0])
        source = self.teacher if teacher else self.correction
        for b in source.buckets:
            b.last_added = 0
        for p in range(3):
            for f in (False, True):
                index = torch.where(valid & (phase == p) & (frozen == f))[0]
                if len(index):
                    arrays = tuple(x[index].detach().cpu().numpy() for x in (*data, ids))
                    source.buckets[p*2+int(f)].add(arrays)
        self.bytes += needed

    def sample(self, count, teacher_fraction=.6):
        import torch
        pieces, counts, freezes = [], [], []
        for phase, number in enumerate(phase_counts(count)):
            nt = int(number*teacher_fraction)
            for source, size in ((self.teacher, nt), (self.correction, number-nt)):
                nf = min(size//5, len(source.buckets[phase*2+1]))
                counts.append(size)
                freezes.append(nf)
                for f, n in ((False, size-nf), (True, nf)):
                    if n:
                        pieces.append(source.buckets[phase*2+int(f)].take(n, self.rng))
        joined = tuple(torch.from_numpy(np.concatenate(xs)).to(self.device) for xs in zip(*pieces))
        self.last_sample_ids = joined[-1]
        self.last_sample = dict(phase_rows=list(phase_counts(count)), source_phase_rows=counts,
            freeze_source_phase_rows=freezes, recent_correction_rows=0, effective_rows=count,
            retained_bytes=self.bytes, resident_bytes=self.cache.bytes, retention='append-all', evicted_rows=0)
        return joined[:6]

    def snapshot(self):
        return dict(protocol='lossless-decision-history-v1', rows_seen=self.rows_seen,
                    bytes=self.bytes, rng=self.rng.bit_generator.state,
                    buckets=[b.snapshot() for source in (self.teacher, self.correction) for b in source.buckets])

    def restore(self, saved, device):
        if saved['protocol'] != 'lossless-decision-history-v1' or saved['bytes'] > self.max_bytes:
            raise ValueError('Incompatible full-history checkpoint or disk budget')
        buckets=[b for source in (self.teacher, self.correction) for b in source.buckets]
        if len(saved['buckets']) != len(buckets):
            raise ValueError('History checkpoint strata differ')
        for bucket, entry in zip(buckets, saved['buckets']):
            bucket.restore(entry)
        self.rows_seen, self.bytes = saved['rows_seen'], saved['bytes']
        self.rng.bit_generator.state = saved['rng']
        self.device = device
