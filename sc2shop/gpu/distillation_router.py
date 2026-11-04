"""Device-side sparse expert routing. Frozen teachers only see assigned rows."""


def compile_router(models, specialists, chunk=256):
    import jax
    import jax.numpy as jnp
    from .jax_training import forward

    def route(parameters, features, templates, units, mask, locked, scales):
        n=features.shape[0]
        heroes=jnp.rint(jnp.expm1(features[:,1].astype(jnp.float32)*5)).astype(jnp.int32)
        rounds=jnp.rint(jnp.expm1(features[:,0].astype(jnp.float32)*5)).astype(jnp.int32)
        locked=jnp.where(rounds<8,-1,locked)
        direct=jnp.full((n,),-1,jnp.int32)
        for hero,index in specialists.items():
            direct=jnp.where(heroes==hero,index,direct)
        ordinary=direct<0
        obs=tuple(jnp.pad(x,((0,1),)+((0,0),)*(x.ndim-1)) for x in (features,templates,units,mask))

        def expert(index,needed):
            params,encoding=parameters[index],models[index][1]
            indices=jnp.nonzero(needed,size=n,fill_value=n)[0]
            indices=jnp.pad(indices,(0,chunk),constant_values=n)
            count=needed.sum()
            logits=jnp.zeros((n+1,mask.shape[1]),jnp.float32)
            values=jnp.zeros((n+1,),jnp.float32)
            def body(state):
                start,logits,values=state
                rows=jax.lax.dynamic_slice(indices,(start,),(chunk,))
                inputs=[x[rows] for x in obs]
                if not encoding.startswith('rich-countdense-menu-roles'):inputs[1]=inputs[1][:,:31]
                lp,v=forward(params,*inputs)
                # Padded rows only write the extra sentinel slot.
                return start+chunk,logits.at[rows].set(lp),values.at[rows].set(v)
            _,logits,values=jax.lax.while_loop(lambda s:s[0]<count,body,(0,logits,values))
            return logits[:n],values[:n]

        outputs=[expert(i,ordinary&((locked<0)|(locked==i))) for i in range(min(4,len(models)))]
        values=jnp.stack([x[1] for x in outputs],1)
        selected=jnp.argmax(values*scales[:len(outputs)],1)
        locked=jnp.where((rounds>=8)&(locked<0),selected,locked)
        selected=jnp.where(locked>=0,locked,selected)
        rows=jnp.arange(n)
        logits=jnp.stack([x[0] for x in outputs],1)[rows,selected]
        value=values[rows,selected]*scales[selected]
        for index in range(4,len(models)):
            lp,v=expert(index,direct==index)
            logits=jnp.where((direct==index)[:,None],lp,logits)
            value=jnp.where(direct==index,v*scales[index],value)
        return logits,value,locked,jnp.where(ordinary,selected,direct)
    return jax.jit(route)


class SparseRouter:
    def __init__(self, reference, chunk=256):
        import torch
        self.specialists=reference.specialists
        self.scales=reference.scales
        self.value_scales=reference.value_scales
        self.locked=reference.locked
        self.parameters=tuple(m.params for m,a in reference.models)
        self.predict=compile_router([(m.params,a['observation_encoding']) for m,a in reference.models],
                                    self.specialists,chunk)

    def reset(self,batch):
        import torch
        self.locked=torch.full((batch,),-1,device=self.scales.device,dtype=torch.long)

    def __call__(self,obs):
        import torch
        import jax
        result=self.predict(self.parameters,*(jax.dlpack.from_dlpack(x) for x in (*obs,self.locked,self.value_scales)))
        logits,values,self.locked,self.selected=tuple(torch.utils.dlpack.from_dlpack(x) for x in result)
        return logits,values
