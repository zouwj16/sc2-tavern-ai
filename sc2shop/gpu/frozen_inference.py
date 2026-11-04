"""Read-only JAX inference with checkpoint tensors captured as constants."""


class FrozenPredictor:
    def __init__(self,params):
        import jax
        from .jax_training import forward
        # Constants let XLA hoist invariant embeddings and BF16 weight packing;
        # each call passes only four observation buffers, not the parameter tree.
        self.forward=jax.jit(lambda features,templates,units,mask:forward(params,features,templates,units,mask))

    def __call__(self,observation):
        import jax
        import torch
        return tuple(torch.utils.dlpack.from_dlpack(x) for x in self.forward(*(jax.dlpack.from_dlpack(x) for x in observation)))
