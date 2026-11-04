"""GPU decision-only replay with the former phase and freeze quotas."""
from .distillation_replay import Recent, Reservoir


def phase_counts(count):
    if count % 256:
        raise ValueError('Balanced learning batch must be a multiple of 256')
    return tuple(n * (count // 256) for n in (86, 85, 85))


class Strata:
    def __init__(self, capacity, recent=False):
        factory = Recent if recent else Reservoir
        phase_capacity = capacity // 3
        self.buckets = [factory(phase_capacity * (1 if frozen else 4) // 5)
                        for phase in range(3) for frozen in (False, True)]

    @property
    def seen(self):
        return sum(b.seen for b in self.buckets)

    @property
    def last_added(self):
        return sum(b.last_added for b in self.buckets)

    def __len__(self):
        return sum(len(b) for b in self.buckets)


def take(bucket, count, exclude=None):
    import torch
    if count == 0:
        return None
    eligible = torch.arange(len(bucket), device=bucket.data[0].device)
    if exclude is not None and len(exclude):
        ordered = exclude.sort().values
        ids = bucket.data[-1]
        positions = torch.searchsorted(ordered, ids).clamp(max=len(ordered)-1)
        eligible = eligible[ordered[positions] != ids]
    if count > len(eligible):
        raise ValueError('Not enough distinct decisions in a replay stratum')
    indices = eligible[torch.randperm(len(eligible), device=eligible.device)[:count]]
    return tuple(x[indices] for x in bucket.data)


class DecisionReplay:
    def __init__(self, capacity=524288, recent_fraction=0., mode='reservoir'):
        if not 0 <= recent_fraction <= 1:
            raise ValueError('Recent correction fraction must be in [0, 1]')
        if mode not in ('reservoir','fifo'):raise ValueError('Unknown replay mode')
        self.teacher, self.correction = Strata(capacity,recent=mode=='fifo'), Strata(capacity,recent=mode=='fifo')
        self.recent = Strata(capacity, recent=True) if recent_fraction else None
        self.recent_fraction = recent_fraction
        self.rows_seen = 0
        self.last_sample = {}

    def add(self, data, teacher):
        import torch
        ids = torch.arange(self.rows_seen, self.rows_seen+len(data[0]), device=data[0].device)
        self.rows_seen += len(data[0])
        valid = data[3].sum(-1) > 1
        rounds = torch.expm1(data[0][:, 0].float()*5).round().long()
        phase = ((rounds-1)//5).clamp(0, 2)
        frozen = data[4].argmax(-1) == 3  # CUDA action layout: freeze=3.
        data = (*data, ids)
        target = self.teacher if teacher else self.correction
        for bucket in target.buckets:bucket.last_added=0
        for p in range(3):
            for f in (False, True):
                indices = torch.where(valid & (phase == p) & (frozen == f))[0]
                if len(indices):
                    rows = tuple(x[indices] for x in data)
                    target.buckets[p*2+int(f)].add(rows)
                    if not teacher and self.recent is not None:
                        self.recent.buckets[p*2+int(f)].add(rows)

    def sample(self, count, teacher_fraction=.6):
        import torch
        pieces, counts, freezes, recent_counts = [], [], [], []
        for phase, number in enumerate(phase_counts(count)):
            teacher_count = int(number*teacher_fraction)
            for source, size in ((self.teacher, teacher_count), (self.correction, number-teacher_count)):
                frozen_count = min(size//5, len(source.buckets[phase*2+1]))
                counts.append(size); freezes.append(frozen_count)
                for frozen, n in ((False, size-frozen_count), (True, frozen_count)):
                    if not n:
                        continue
                    bucket = source.buckets[phase*2+int(frozen)]
                    recent = self.recent.buckets[phase*2+int(frozen)] if source is self.correction and self.recent else None
                    nr = min(round(n*self.recent_fraction), len(recent)) if recent is not None else 0
                    fresh = take(recent, nr) if nr else None
                    historical = take(bucket, n-nr, exclude=None if fresh is None else fresh[-1])
                    pieces.extend(x for x in (fresh, historical) if x is not None)
                    recent_counts.append(nr)
        joined = tuple(torch.cat(xs) for xs in zip(*pieces))
        self.last_sample_ids = joined[-1]
        self.last_sample = dict(phase_rows=list(phase_counts(count)), source_phase_rows=counts,
            freeze_source_phase_rows=freezes, recent_correction_rows=sum(recent_counts), effective_rows=count)
        return joined[:6]
