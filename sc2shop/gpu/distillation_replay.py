"""GPU uniform reservoirs or FIFO windows and broad, without-replacement supervised batches."""


class Reservoir:
    def __init__(self,capacity):
        self.capacity=capacity
        self.data=None
        self.keys=None
        self.seen=0
        self.last_added=0

    def add(self,data):
        import torch
        count=len(data[0]);self.seen+=count
        previous=len(self)
        keys=torch.rand(count,device=data[0].device,dtype=torch.float64)
        if self.data is not None:
            keys=torch.cat((self.keys,keys))
            data=tuple(torch.cat((old,new)) for old,new in zip(self.data,data))
        keep=keys.topk(min(self.capacity,len(keys)),sorted=False).indices
        self.last_added=int((keep>=previous).sum())
        self.keys=keys[keep]
        self.data=tuple(x[keep] for x in data)

    def take(self,count):return take(self,count)

    def __len__(self):return 0 if self.keys is None else len(self.keys)


class Recent:
    """FIFO window: the newest ``capacity`` rows in their natural composition."""
    def __init__(self, capacity):
        self.capacity, self.seen = capacity, 0
        self.storage = None
        self.count = self.cursor = 0
        self.last_added=0

    @property
    def data(self):
        # Sampling needs the newest FIFO membership, not chronological storage.
        return None if self.storage is None else tuple(x[:self.count] for x in self.storage)

    def add(self, data):
        import torch
        size=len(data[0]);self.seen+=size
        self.last_added=min(self.capacity,size)
        if not size:return
        if self.storage is None:
            self.storage=tuple(torch.empty((self.capacity,*x.shape[1:]),device=x.device,dtype=x.dtype) for x in data)
        if size>=self.capacity:
            for target,source in zip(self.storage,data):target.copy_(source[-self.capacity:])
            self.count=self.capacity;self.cursor=0
            return
        first=min(size,self.capacity-self.cursor)
        for target,source in zip(self.storage,data):
            target[self.cursor:self.cursor+first].copy_(source[:first])
            if first<size:target[:size-first].copy_(source[first:])
        self.cursor=(self.cursor+size)%self.capacity
        self.count=min(self.capacity,self.count+size)

    def take(self,count):return take(self,count)

    def __len__(self):
        return self.count


def take(buffer,count):
    import torch
    if count>len(buffer):raise ValueError('Batch exceeds replay; do not silently repeat samples')
    index=torch.randperm(len(buffer),device=buffer.data[0].device)[:count]
    return tuple(x[index] for x in buffer.data)


class DeviceReplay:
    def __init__(self,capacity=524288,mode='reservoir',decision_only=False):
        # A reservoir keeps a uniform sample of all history, so late in a run it
        # barely refreshes and repeated passes overfit an almost fixed set; FIFO
        # keeps the newest rows in their natural decision composition.
        if mode not in ('reservoir','fifo'):raise ValueError('Unknown replay mode')
        factory=Recent if mode=='fifo' else Reservoir
        self.teacher=factory(capacity)
        self.correction=factory(capacity)
        self.decision_only=decision_only
        self.specialist_multiplier=1.
        self.hero_multipliers={}
        self.specialist_ids=()
        self.last_sample={}

    def add(self,data,teacher):
        target=self.teacher if teacher else self.correction
        if self.decision_only:
            valid=data[3].sum(-1)>1
            data=tuple(x[valid] for x in data)
            if not len(data[0]):
                target.last_added=0
                return
        target.add(data)

    def sample(self,count,teacher_fraction=.6):
        import torch
        teachers=count if not len(self.correction) else round(count*teacher_fraction)
        correction=count-teachers
        if self.specialist_ids:
            from .distillation_sampling_control import weighted_take
            pieces=[];actual=available=0;hero_rows={str(h):0 for h in self.hero_multipliers}
            for source, size in ((self.teacher,teachers),(self.correction,correction)):
                if not size:continue
                data, used, pool_count=weighted_take(source,size,self.specialist_multiplier,self.specialist_ids,self.hero_multipliers)
                pieces.append(data);actual+=used;available+=pool_count
                if hero_rows:
                    heroes=torch.expm1(data[0][:,1].float()*5).round().long()
                    for hero in hero_rows:hero_rows[hero]+=int((heroes==int(hero)).sum())
            self.last_sample=dict(specialist_multiplier=self.specialist_multiplier,
                hero_multipliers={str(k):v for k,v in self.hero_multipliers.items()},hero_rows=hero_rows,
                specialist_rows=actual,specialist_available_rows=available,
                specialist_actual_fraction=actual/count,
                teacher_rows=teachers,correction_rows=correction,effective_rows=count)
            return tuple(torch.cat(xs) for xs in zip(*pieces))
        self.last_sample=dict(specialist_multiplier=1.,effective_rows=count)
        result=self.teacher.take(teachers)
        if correction:
            result=tuple(torch.cat((a,b)) for a,b in zip(result,self.correction.take(correction)))
        return result
