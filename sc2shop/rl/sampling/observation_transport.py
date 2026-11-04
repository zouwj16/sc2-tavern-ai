"""Lossless worker-local sequence ids shared by rollout and inference packets."""
import numpy as np


def pack_observations(observations,table):
    ids,new,positions=[],[],[]
    for obs in observations:
        for sequence in [obs['context']]+obs['sequences']:
            sequence=np.asarray(sequence,dtype=np.float32)
            key=(len(sequence),sequence.tobytes())
            index=table.get(key)
            if index is None:
                index=table[key]=len(table)
                new.append(sequence);positions.append(len(ids))
            ids.append(index)
    names=list(observations[0])
    return dict(names=names,base=len(table)-len(new),new=new,
        ids=np.asarray(ids,np.int64).reshape(len(observations),-1),positions=np.asarray(positions,np.int64),
        fixed={k:np.stack([o[k] for o in observations]) for k in names if k not in ('context','sequences')})


def pack_requests(requests,table):
    return dict(worker=requests[0][0],observations=pack_observations([r[1] for r in requests],table),
                routing=[(r[2],r[3] if len(r)>3 else True) for r in requests])


class InferenceObservations:
    """One coordinator canonicalizes only newly received raw sequences."""
    def __init__(self):
        self.sequences=[];self.lookup={};self.workers={}

    def unpack(self,packet):
        worker=packet['worker'];packed=packet['observations']
        mapping=self.workers.get(worker,np.empty(0,np.int64))
        added=[]
        for sequence in packed['new']:
            key=(len(sequence),sequence.tobytes());index=self.lookup.get(key)
            if index is None:
                index=self.lookup[key]=len(self.sequences);self.sequences.append(sequence)
            added.append(index)
        if added:
            mapping=np.r_[mapping,np.asarray(added,np.int64)];self.workers[worker]=mapping
        ids=mapping[packed['ids']]
        requests=[]
        for i,(names,need_student) in enumerate(packet['routing']):
            values=[self.sequences[k] for k in ids[i]]
            obs={key:values[0] if key=='context' else values[1:] if key=='sequences' else packed['fixed'][key][i]
                 for key in packed['names']}
            obs['_sequence_ids'],obs['_sequence_bank']=ids[i],self.sequences
            requests.append((worker,obs,names,need_student))
        return requests
